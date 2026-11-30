# Tagged AI Destinations & Outbound Policy Gate (PR 1 Design)

**Date:** 2026-11-30  
**Branch:** `feat/ai-trust-gate`  
**Status:** Design ready for confirmation before implementation planning  
**Target size:** ~390–430 net production LOC (~26–30 Python files + `tach.toml`), ~1:1 test:prod LOC

## 1. Goal & Scope

Give MindRoom operators explicit, declarative, fail-closed control over which configured AI endpoints MindRoom may send data to, and an offline audit view showing every outbound AI call site in a deployment.

### Design principles
- **Explicit operator trust model:** Nothing is trusted by default — neither hosted cloud APIs nor local loopback endpoints. Every configured AI destination starts with `tags: []` and is only trusted for the tags the operator explicitly attaches to it.
- **One universal policy rule:** Every policy scope only *adds* required tags. A destination is permitted iff `required_tags ⊆ destination_tags`.
- **Gate at the ~6 outbound choke points, not per room:** Zero mutable Matrix room state machines, zero cross-room Mandatory Access Control (MAC) taint-tracking, and zero coupling to Matrix tools, triggers, room-tree, or shared-store history cutoffs.
- **No silent behavior change when unconfigured:** An empty default `ai_policy` permits everything, preserving full backwards compatibility for existing deployments.

### Non-goals & roadmap split
- **PR 1 (this spec):** Instance-wide `ai_policy` (`require_tags`, `by_purpose`, `tool_tags`), destination `tags` on every configured AI endpoint, fail-closed enforcement at all 6 outbound choke points, startup/validate warnings, and `mindroom config ai-policy` offline audit CLI.
- **PR 2 (planned follow-up, ~200–250 LOC):** Agent trust zones (`AgentConfig.require_ai_tags`) allowing individual agents (and their subagents, tools, and delegated jobs) to monotonically tighten required tags on top of PR 1's policy evaluator.
- **Explicit boundary (documented, not built in-process):** Strict multi-room confidentiality against arbitrary exfiltration via `shell`, `browser`, MCP servers, or custom plugins is a deployment/network boundary (dedicated MindRoom instance + egress allowlist), not in-process Matrix room MAC.
- **Out of scope for PR 1:** Changing `thread_summary` model-selection precedence to respect `room_models`. Today `resolve_thread_summary_model_name()` checks `room_thread_summary_models` → `defaults.thread_summary_model` → `"default"`; making `room_models` override `defaults.thread_summary_model` would silently displace an intentional `local-fast` summary model with a cloud coding model. PR 1 strictly audits and gates the model MindRoom already selects.

---

## 2. Configuration Schema

### 2.1 Tag type (`AITags`)
Defined in a new leaf module `src/mindroom/config/ai_policy.py`:
- Type: `list[str]` (YAML-safe for `yaml_io.safe_dump`).
- Normalization & validation: each entry is stripped and must match `^[a-z0-9][a-z0-9._-]{0,63}$` (lowercase slugs such as `trusted`, `local`, `zdr`, `eu`, `self-hosted`).
- Rejects blanks, whitespace, uppercase characters (prevents `Local` vs `local` silent mismatches), globs/wildcards, and duplicate entries.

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

A tag on a destination attests whatever endpoints that route can reach (including dashboard/env base URLs and provider-side routing). It is an operator attestation of a configured destination, not a hostname allowlist.

### 2.3 Root `ai_policy` block (`Config.ai_policy`)

```python
AIPurpose = Literal[
    "reply",       # Agent & team turns (and default for build_model_provider / plugin_api)
    "compaction",  # History compaction summaries (defaults to agent's own model, distinct from summary)
    "routing",     # Router LLM & ad-hoc team-mode formation LLM
    "judgment",    # Probability judgments & LLM judgments
    "summary",     # Thread summaries, room topics, call transcript notes
    "memory",      # Mem0 LLM, file-memory auto-flush, knowledge graph, chunk context, skill learning
    "embedding",   # Knowledge bases, file-memory semantic search, Mem0 embedder, graph embedder, health probe
    "rerank",      # Cohere, SentenceTransformers, Vertex AI, TypeSafe & OpenAI Decisions rerankers
    "speech",      # Voice STT, dictation, call transcript STT, call TTS/realtime/live, voice.intelligence LLM
    "ai_tool",     # External AI-service toolkits (and CLI avatar generation)
]

class AIPolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    require_tags: AITags = Field(
        default_factory=list,
        description="Tags every outbound AI destination must declare (AND semantics)",
    )
    by_purpose: dict[AIPurpose, AITags] = Field(
        default_factory=dict,
        description="Additional required tags per AI purpose (strictly additive on top of require_tags)",
    )
    tool_tags: dict[str, AITags] = Field(
        default_factory=dict,
        description="Explicit trust tags for AI-service toolkits, keyed by canonical tool name",
    )
```

`tool_tags` keys are canonicalized through `canonical_tool_name()` and reject duplicates after canonicalization.

### 2.4 Evaluation semantics (pure additive AND)

In `src/mindroom/ai_policy.py` (leaf module depending only on `mindroom.config.ai_policy` and `mindroom.logging_config`):

```python
def effective_required_tags(
    policy: AIPolicyConfig,
    purpose: AIPurpose,
    *,
    extra_required: Collection[str] = (),
) -> frozenset[str]:
    return frozenset(policy.require_tags) | frozenset(policy.by_purpose.get(purpose, ())) | frozenset(extra_required)
```

- A destination with `tags` is allowed iff `effective_required_tags(...) <= frozenset(tags)`.
- `by_purpose` can only **tighten** — it can never weaken a global `require_tags` baseline. Operators who want global unrestricted with selective tightening omit root `require_tags` and specify only `by_purpose`. Operators who want "local OR zero-data-retention cloud" tag both with a shared baseline tag (e.g. `trusted`) and tighten sensitive purposes with `local`.
- `policy.is_active` is `bool(policy.require_tags or any(policy.by_purpose.values()))`.

### 2.5 Illustrative mixed-trust config example

```yaml
ai_policy:
  require_tags: [trusted]
  by_purpose:
    embedding: [local]
    speech: [local]
    summary: [local]
    routing: [local]
  tool_tags:
    matrix_voice_message: [trusted, local]  # self-hosted TTS endpoint

models:
  cloud-zdr:
    provider: anthropic
    id: claude-example
    tags: [trusted, zdr]
  local-fast:
    provider: ollama
    id: local-fast-example
    tags: [trusted, local]
  untagged-experimental:
    provider: openrouter
    id: experimental-example
    # tags: [] -> blocked everywhere

memory:
  embedder:
    provider: openai
    tags: [trusted, local]
    config:
      model: local-embed-example
      host: http://embedder.internal:8000/v1

voice:
  stt:
    provider: openai_compatible
    model: local-stt-example
    host: http://speech.internal:8000/v1
    tags: [trusted, local]
  intelligence:
    model: local-fast

reranker:
  provider: typesafe
  tags: [trusted, zdr]

judgments:
  default:
    provider: typesafe
    tags: [trusted, zdr]
```

---

## 3. Purpose Mapping Across All LLM Callers

`build_model_provider(config, runtime_paths, model_name="default", *, execution_identity=None, purpose: AIPurpose = "reply")` stays 100% backwards-compatible for `mindroom.plugin_api.build_model_provider` callers.

| Purpose | Call sites |
|---|---|
| `reply` (default) | `agents.py`, `ai.py`, `teams/members.py`, `plugin_api` callers |
| `compaction` | `history/summarizer.py`, `response_runner.py` (manual compaction), `orchestration/idle_compaction_runtime.py` |
| `routing` | `routing.py`, `teams/formation.py` |
| `judgment` | `judgment/llm.py` |
| `summary` | `thread_summary/generation.py`, `topic_generator.py`, `call_transcripts/notes.py` |
| `memory` | `memory/auto_flush.py`, `knowledge_graph/clients.py`, `knowledge/chunk_context.py`, `skill_learning/reviewer.py` |
| `speech` | `voice/handler.py` (`_process_transcription` transcript normalization) |

Two subtle call sites handled explicitly:
1. **`model_token_counter` (`providers/registry.py`)**: local-only tokenization makes zero outbound network calls; it calls `_build_single_provider(..., enforce_policy=False).token_counter` so history sizing never fails spuriously on a blocked model.
2. **`skill_learning/reviewer.py::_fork`**: forks `captured.model` (which was built under `purpose="reply"`). Before returning a fork, check `is_model_allowed(config, captured.model_name, purpose="memory")`; if `memory` requires stricter tags than `reply`, skip the fork so the review goes through the `memory`-gated builder instead.

---

## 4. The 6 Outbound Choke Points & Violation Behavior

### Exception type: `AIPolicyError(RuntimeError)`
Defined in `src/mindroom/ai_policy.py` with structured attributes (`purpose`, `destination`, `missing_tags`, `required_tags`, `destination_tags`).
- **Intentionally NOT a `ProviderError` subclass:** none of `retrying_stream`, `guidance_retry_stream`, `media_fallback_stream`, `connectivity_retry_stream`, or `fallback_stream` catch it, so a blocked primary **never retries**, **never downloads remote media**, **never cools down a route**, and **never silently substitutes** an outage fallback.
- Formatted cleanly in `src/mindroom/error_handling.py` (`describe_reply_error`): non-retryable `"Blocked by AI policy"` message naming destination, purpose, and missing tags (no secrets, no raw URLs).

### Choke point summary

| # | Boundary & Files | Gate Mechanics | Violation Behavior |
|---|---|---|---|
| **1** | **LLM Pipeline**<br>`providers/registry.py`<br>`error_handling.py`<br>12 single-line `purpose=` callers | 1. **Build-time check** in `_build_single_provider` *before* `configured_model()` / `_build_adapter()` (prevents credential reads, SDK init, and `claude_code`/`github_copilot` optional dep installs).<br>2. **Stream-time gate stage** (`_policy_gate_stage`) wrapped outside `wrap_provider` (before `remote_media_stream` URL fetches) and outside `fallback_stream` (covers cached providers and PR 2 per-turn scopes).<br>3. **Fallback filtering:** always pass `allow_fallback` into `fallback_stream` combining `is_model_allowed(config, candidate_ref, purpose=purpose)` with `_budget_allows_fallback` so an allowed primary failing over on outage/quota skips disallowed fallbacks before `member.build()` runs.<br>4. `budgets.fallback_model`, `cold_cache.cheap_model`, `compaction.fallback_model`, and `run_subagent(model=...)` all flow through `build_model_provider` and are gated automatically. | **Fail-closed (`AIPolicyError`).** Callers already designed to degrade gracefully (`voice._process_transcription` → raw transcript, `teams.formation` → fallback mode, `topic_generator` → `None`, `judgment/llm.py` → abstention) catch it naturally. |
| **2** | **Embeddings & Mem0**<br>`embeddings/factory.py`<br>`embeddings/embedder_health.py`<br>`memory/config.py` | 1. `create_configured_embedder` enforces `memory.embedder.tags` under `purpose="embedding"` before credential/SDK init and returns a thin `_PolicyGatedEmbedder(inner, ...)` that re-checks on every `embed()`/`aembed()`.<br>2. `embedder_client_signature()` includes `sorted(config.memory.embedder.tags)` and `sorted(effective_required_tags(config.ai_policy, "embedding"))` — invalidates in-memory runtime read handles on policy/tag hot-reload with **zero re-embedding**.<br>3. `embedder_health.py`: `_bound_probe_client_timeout` unwraps `getattr(embedder, "inner", embedder)` to preserve timeout bounds; `handle_embedder_config_reload` also checks policy changes.<br>4. `create_memory_instance` (`memory/config.py`) gates **both** `memory.embedder.tags` (`embedding`) and `memory.llm.tags if memory.llm else ()` (`memory`) *before* `ensure_optional_deps` / `AsyncMemory.from_config` (which can contact Ollama during init). | **Fail-closed (`AIPolicyError`).** `probe_embedder` surfaces the policy error cleanly without sending a probe request. |
| **3** | **Reranker**<br>`knowledge/rerank.py`<br>`knowledge/utils.py`<br>`knowledge/retrieval.py`<br>`judgment/rerank.py` | `configured_reranker(config, runtime_paths)` passes `config.ai_policy` into `_DeferredReranker` → `build_reranker(reranker_cfg, runtime_paths, ai_policy=...)`. Checks `reranker_cfg.tags` under `purpose="rerank"` *before* `_rerank_thread.submit`, `sentence_transformers` install, Google ADC refresh, or `create_judgment_reranker` (which also forwards `ai_policy` to `create_batch_evaluator`). | `build_reranker` raises `AIPolicyError`; `retrieve()` treats `AIPolicyError` alongside `JudgmentError` (concise warning, no traceback, preserves hybrid BM25+vector order). |
| **4** | **Judgments**<br>`judgment/evaluator.py`<br>`judgment/answers.py` | Checks probability backends (`typesafe`, `openai_decisions`) against `purpose="judgment"` (or `"rerank"` for batch reranker) both at factory time (returns `None` + warning log) and on evaluation in `_logged_evaluator`. Catches `AIPolicyError` from `LLMJudgmentConfig` and returns `JudgmentResult(decision=None, failure="policy_blocked")`. Adds `"policy_blocked"` to `JudgmentFailure`. | **Graceful abstention** (`None` evaluator / `failure="policy_blocked"`), matching every judgment consumer's safe-fallback contract (e.g. `contacts` falls back to human approval). |
| **5** | **Speech & Calls**<br>`voice/handler.py`<br>`matrix_rtc/call_backends.py`<br>`matrix_rtc/call_manager.py` | 1. `resolve_stt_connection` & `transcribe_speech` check `config.voice.stt.tags` under `purpose="speech"` before reading keys or creating `httpx.AsyncClient` — single gate covers Matrix voice messages, composer dictation (`api/dictation.py` returns unavailable before reading audio), and call transcripts (`call_transcripts/transcriber.py`).<br>2. **No raw-audio bypass:** when `voice.stt` is explicitly blocked by `ai_policy`, `prepare_voice_message` does **not** attach raw audio with `VOICE_RAW_AUDIO_FALLBACK_KEY=True` (prevents bypassing `speech` policy by forwarding raw audio to a non-`speech` chat model); it skips audio attachment and logs `voice_stt_blocked_by_ai_policy`.<br>3. `resolve_voice_backend(..., ai_policy=config.ai_policy)` checks `RealtimeCallProfile.tags` / `LiveCallProfile.tags` or both `CascadedCallProfile.{stt,tts}.tags` under `purpose="speech"` before credential lookup; `call_manager.py` passes `ai_policy` at both probe & join sites. | **Fail-closed unavailability** (`None` → refusal / `config_skip` before audio upload or LiveKit/SFU/OpenAI connect; no tight retry loop). |
| **6** | **AI-Service Tools**<br>`tool_system/{declarations,registration,agent_tools,metadata}.py`<br>`config/worker_projection.py`<br>`avatar_generation.py`<br>`cli/doctor.py` | 1. Add `ai_service_tool: bool = False` to `ToolMetadata` and `register_tool_with_metadata` (for plugins; omitted from `tools_metadata.json` export), backed by one centralized `BUILTIN_AI_SERVICE_TOOLS: frozenset[str]` in `tool_system/declarations.py` covering the 20 built-in external AI/hybrid toolkits:<br>• Direct AI / hosted-memory APIs (12): `openai`, `gemini`, `groq`, `cartesia`, `eleven_labs`, `fal`, `replicate`, `modelslabs`, `lumalabs`, `claude_agent`, `mem0`, `zep`.<br>• Hybrid AI search/extract/speech (8): `matrix_voice_message`, `agentql`, `scrapegraph`, `tavily`, `linkup`, `exa`, `jina`, `firecrawl`.<br>*(Non-AI tools like `shell`, `browser`, `duckduckgo`, `serper`, `website`, MCP servers, and internal tools already gated by Choke Points 1–3 are `False`.)*<br>2. Filter blocked AI tools in `AgentTools` (`agent_tools.py`) so agents, deferred tools, `mindroom-agent`, workflows, and headless runs never see or spend tokens on them.<br>3. Enforce in `get_tool_by_name` (`metadata.py`) *before* `ensure_tool_deps` / SDK import / client init; forward `ai_policy` in `worker_projection.py` so isolated workers enforce it too.<br>4. Gate `avatar_generation.py` under `purpose="ai_tool"` (`tool_tags.get("avatar_generation", ())`) and skip blocked inference probes in `cli/doctor.py`. | **Omitted from `AgentTools`; fail-closed `AIPolicyError` on direct construction or worker invocation.** |

---

## 5. Validation, Hot-Reload & Offline Audit CLI

### 5.1 Config validation vs runtime enforcement
- **Config load (`Config.model_validate`):** fails **only** on schema/syntax errors (invalid tag format, duplicate tags, unknown `by_purpose` key, duplicate canonical `tool_tags` key). It intentionally **never** rejects a valid mixed config where some destinations are blocked — so flipping `ai_policy.require_tags: [local]` as an emergency kill switch always hot-reloads cleanly.
- **`mindroom config validate` & startup/reload (`orchestration/config_warnings.py`):** emits non-blocking warnings when `ai_policy.is_active` and any enabled call site resolves to `BLOCK` (or a fallback chain contains blocked candidates).
- **CI / NixOS strict check:** `mindroom config ai-policy --strict` exits `1` when any active call site is `BLOCK`.

### 5.2 Offline audit CLI: `mindroom config ai-policy`
- Command under `config_app` (`rich_help_panel="Inspect"`), options: `--path/-p`, `--json`, `--strict`, `--blocked-only`.
- Backed by `src/mindroom/ai_policy_audit.py` (shared with `orchestration/config_warnings.py`, so runtime never imports CLI modules).
- **Strictly offline & secret-free:** resolves no credentials, constructs no SDK clients, contacts no endpoints, and emits only config paths/aliases, purposes, tag lists, and verdicts.
- **Complete active-site inventory:**
  - `agents.<name>` (`reply`, plus `cheap_model` and `compaction.{model,fallback_model}` when set) with flattened `fallbacks`
  - `teams.<name>` (`reply`) with `fallbacks`
  - `room_models.<room>` (`reply`), `room_thread_summary_models.<room>` (`summary`)
  - `budgets.fallback_model` (`reply`, when `budgets` configured)
  - `router.model` (`routing`)
  - Active judgments (`judgment`): `router.judgment`, per-agent `participation`/`mid_turn`/`cold_cache`/`contacts`, and defined `judgments.<alias>` (`LLMJudgmentConfig` resolves target model's tags + fallbacks)
  - `defaults.thread_summary_model` (`summary`), `defaults.compaction.{model,fallback_model}` (`compaction`), `calls.transcripts.notes_model` (`summary`)
  - `memory.embedder` (`embedding`, when any semantic index/Mem0/graph is active), `memory.llm` (`memory`, when `backend == "mem0"`, showing implicit `ollama/default` with `[]` if unset), `memory.auto_flush.extractor.model` (`memory`), `knowledge_graph.model` (`memory`), `knowledge_bases.<id>.chunk_context_model` (`memory`), `skill_learning.model` (`memory`)
  - `reranker` (`rerank`, when configured)
  - `voice.stt` (`speech`, when voice/dictation/call transcripts enabled), `voice.intelligence.model` (`speech`, when voice enabled), active `calls.agents` → `calls.profiles.<name>` (`speech` for `realtime`/`live`/`cascaded.{stt,tts}` plus `reply` for `live.agent_model` and `cascaded.model`)
  - Enabled `ai_service_tool`s (`ai_tool`), read from pre-filter authored tool facts so blocked tools remain visible in the audit alongside owning agents and `tool_tags`.

### 5.3 Reload boundary (stated honestly)
- Hot-reloaded `Config` immediately governs every subsequent request at all 6 choke points, invalidates cached embedder handles via `embedder_client_signature`, and resets embedder health probes.
- In-flight HTTP requests and already-spawned knowledge refresh child processes finish their current batch; no cross-process polling daemon is introduced.

---

## 6. PR 2 Compatibility (`AgentConfig.require_ai_tags`)

PR 1's pure evaluator already takes `extra_required: Collection[str] = ()`. When PR 2 adds `AgentConfig.require_ai_tags` (~200–250 LOC):
1. Add monotonic requirement propagation (`ContextVar` for in-turn helpers + explicit serialization across subagent continuations, background jobs, and worker requests).
2. Read the active scope's `extra_required` inside `effective_required_tags()` — **zero choke-point rewrites**, because every PR 1 choke point already checks at call/stream time.
3. Add per-agent `AgentTools` filtering (+2 LOC), runtime tool-hook enforcement for delegated stricter scopes, and per-agent rows in `ai_policy_audit.py`.

---

## 7. Verification & Zero-Request Canary Plan (~380–440 test LOC)

Two focused test files matching the ~1:1 test:prod target:

1. **`tests/test_ai_policy.py` (~190–210 LOC):**
   - Tag validation (slug regex, lowercase, uniqueness, invalid `by_purpose`, canonicalized `tool_tags`); `tags` on all 6 destination models + `name@level` inheritance.
   - Additive AND semantics (`require_tags` + `by_purpose` + `extra_required`), inactive default, `tool_tags`.
   - Realistic mixed-trust config audit test covering all call sites, fallback breakdown, `--json` schema (asserting no secrets), `--strict` exit codes (`0` vs `1`), `config validate` warning, and `worker_projection` forwarding `ai_policy`.
2. **`tests/test_ai_policy_enforcement.py` (~190–230 LOC) — Zero-Request Canary:**
   - Shared `forbid_outbound_network` fixture counting and failing any call to `httpx.Client.send`, `httpx.AsyncClient.send`, `httpx2.Client.send`, `httpx2.AsyncClient.send`, `socket.create_connection`, and `ensure_optional_deps`, with seeded fake credentials (so missing-key paths can never mask a broken gate) and a counter asserted outside any `try/except` block (plus a permitted control proving the transport spy fires when allowed).
   - Verifies zero outbound requests across all 6 choke points:
     1. LLM: blocked primary (`AIPolicyError`, no retry, no failover), stream-time gate on cached provider (before `remote_media_stream`), allowed primary failing over past a blocked fallback to a permitted fallback, blocked `budgets.fallback_model`, `skill_learning._fork` skipping stricter `memory` reuse, permitted `model_token_counter`.
     2. Embeddings & Mem0: `create_configured_embedder`, `_PolicyGatedEmbedder.embed`/`aembed`, `probe_embedder`, `embedder_client_signature` invalidation on policy reload (while vector index signature stays unchanged), `create_memory_instance` (blocked embedder and blocked/implicit `memory.llm`).
     3. Reranker: `build_reranker` (Cohere, Vertex AI, SentenceTransformers, TypeSafe, OpenAI Decisions) + `retrieve()` keeping hybrid order without traceback.
     4. Judgments: probability (`typesafe`, `openai_decisions`) and `llm` judgment abstaining cleanly (`None` / `failure="policy_blocked"`).
     5. Speech & Calls: `resolve_stt_connection`, `transcribe_speech`, dictation unavailability, `prepare_voice_message` suppressing raw-audio fallback when STT is blocked by policy, `_process_transcription` falling back to raw transcript, `resolve_voice_backend` for `realtime`, `live`, and `cascaded` STT/TTS.
     6. AI-service tools: `AgentTools` hiding untagged AI tools while keeping non-AI and tagged tools, `get_tool_by_name` raising `AIPolicyError` before `ensure_tool_deps`, `avatar_generation` blocked when policy active.

---

## 8. File-by-File Net Prod LOC Budget

| Area | Files | Est. Net Prod LOC |
|---|---|---:|
| Config schema (`src/mindroom/config/ai_policy.py`) | 1 new | ~48 |
| Runtime policy gate (`src/mindroom/ai_policy.py`) | 1 new | ~65 |
| Offline audit engine (`src/mindroom/ai_policy_audit.py`) | 1 new | ~85 |
| Config `tags` / `ai_policy` / `worker_projection` (`config/{models,memory,judgment,knowledge,voice,calls,main,worker_projection}.py`) | 8 | ~22 |
| Choke Point 1: `providers/registry.py` (+26), `error_handling.py` (+6), `skill_learning/reviewer.py` (+2), 11×1L `purpose=` args | 3 + 11×1L | ~45 |
| Choke Point 2: `embeddings/factory.py` (+18), `embeddings/embedder_health.py` (+3), `memory/config.py` (+8) | 3 | ~29 |
| Choke Point 3: `knowledge/{rerank,utils,retrieval}.py`, `judgment/rerank.py` | 4 | ~15 |
| Choke Point 4: `judgment/{evaluator,answers}.py` | 2 | ~18 |
| Choke Point 5: `voice/handler.py` (+14), `matrix_rtc/{call_backends,call_manager}.py` (+12) | 3 | ~26 |
| Choke Point 6: `tool_system/{declarations,registration,agent_tools,metadata}.py` (+26), `avatar_generation.py` (+3), `cli/doctor.py` (+5) | 6 | ~34 |
| CLI & warnings: `cli/config.py` (+28), `orchestration/config_warnings.py` (+6) | 2 | ~34 |
| **Total net prod LOC** | **~33 Python files** *(incl. 11×1L caller args)* **+ `tach.toml`** | **~421 LOC** |

### Module dependency boundaries (`tach.toml`)
- `mindroom.config.ai_policy` → `depends_on = ["mindroom.config.tool_aliases"]`
- `mindroom.ai_policy` → `depends_on = ["mindroom.config.ai_policy", "mindroom.logging_config"]` (leaf; no import of `mindroom.config.main`, zero cycles)
- `mindroom.ai_policy_audit` → `depends_on = ["mindroom.ai_policy", "mindroom.config.*", "mindroom.tool_system.agent_tools", "mindroom.tool_system.declarations"]` (imported by `mindroom.cli.config` and `mindroom.orchestration.config_warnings`)
