# Room Model Lock & Privacy Fence Design

**Date:** 2026-11-29  
**Status:** Approved for implementation (revised with GPT-6.2 Astra & Opus 5.5 review feedback + explicit operator trust model)  
**Target repos:** `mindroom` (backend, Phase 1), `mindroom-chat` (client UI, Phase 2)

---

## 1. Problem & Intent

In MindRoom today, setting a room model (`room_models`, `!room_model`, or Room Settings › MindRoom › **Model**) only governs the main chat turn (agent/team reply, router LLM, listening, and subagent defaults). A room configured to use a specific trusted model still silently sends room content to other models and AI services through more than a dozen pathways:

- **Default-on pathways:** automatic thread titles/summaries (`defaults.thread_summary_model` ignores `room_models` and `!room_model`), and `mem0` embeddings (`memory.embedder` defaults to OpenAI `text-embedding-3-small`).
- **Config-triggered pathways:** centralized `judgments:` (`typesafe`, `openai_decisions`, or another `llm`), explicit `compaction.model`/`fallback_model`, `models.<x>.fallbacks`, `budgets.fallback_model`, `cold_cache` switches to `cheap_model`, ad-hoc team mode selection (`config.router.model`), `memory.auto_flush` (uses the agent's authored model), `knowledge_graph.model`, `reranker:`, `voice.stt`, `voice.intelligence.model`, `calls.transcripts.notes_model`, `calls.profiles`, `skill_learning.model`, `!model`, `run_subagent(model=...)`, and dedicated AI-service tools (`openai`, `gemini`, `groq`, `eleven_labs`, `cartesia`, `claude_agent`, `fal`, `replicate`, `lumalabs`, `modelslabs`, `matrix_voice_message`).
- **Indirect cross-room exits:** memories written from a locked room (`memory.auto_flush`, `mem0`, `memory` tool writes, `matrix_rtc/transcript.py`, `skill_learning`), workspace `thread_exports` read by `dreaming`/`prompt_curation`, reactive triggers posting locked text into another room, cross-room thread fork prefixes (`_with_fork_prefix`), call briefs from origin rooms (`call_origin.py`), and cross-room Matrix read tools (`matrix_message(read)`, `matrix_room`, `matrix_api`) pulling locked-room history into another room's model.

### Trust Model & Intended Outcome

**Neither cloud nor local is trusted by default.** Trust is always explicit operator authorization:

> *"In this room, MindRoom may only send room content to the explicitly allowed model alias(es) — whether local or trusted cloud (e.g., ZDR) — and to global AI services explicitly marked `allow_in_locked_rooms: true`. Never silently leak to any other model or AI service, never persist locked-room content into cross-room memory/skills/exports, and never let another less-strict room read or copy locked-room messages."*

### Explicit Scope & Non-Goals (v1)

- **In scope (v1):**
  - Every LLM call, judgment backend, embedder, reranker, speech/call service, and dedicated AI-service tool triggered by locked-room data.
  - Cross-room MindRoom isolation: memory writes (`auto_flush`, `mem0`, `memory` tool, call transcripts), `skill_learning`, `knowledge_graph`, workspace `thread_exports` + `dreaming` gating, cross-room reactive triggers, cross-room fork prefixes & call briefs, and cross-room Matrix reads/sends.
  - 3-state fail-closed outbound enforcement (`UNSCOPED` / `UNLOCKED` / `RoomModelPolicy`) across async tasks, detached `Context()` tasks, subagents, workflows, worker leases, and RTC calls.
  - Both YAML config (operator hard ceiling) and Matrix room state / chat commands / MindRoom Chat UI.
- **Explicit non-goals (v1):**
  - **General non-AI tools (`shell`, `browser`, `website`, `serper`, `edit_file`, etc.)** remain governed by each agent's configured tool list. Both Room Settings and `!room_model lock` surface an explicit warning naming any agent in the room that has external/network tools.
  - **Historical disclosures:** locking constrains processing from activation onward (and retracts workspace thread exports). It cannot un-send prior external API calls or purge previously extracted memories.
  - **Outside MindRoom:** cannot control Matrix federation, other bots in the room, or human participants copying messages.

---

## 2. User-Facing Interface

Core principle: **separate model preference ("what replies by default?") from model permission ("what is allowed to see this room's data?").**

### 2.1 YAML Configuration

#### A. Per-room model allowlist (`room_allowed_models`)

Top-level `room_allowed_models: dict[str, list[str]]` alongside `room_models` and `room_thread_summary_models` in `src/mindroom/config/main.py`:

```yaml
room_allowed_models:
  private: [local, local-fast]           # managed room key
  "!abc123:mindroom.chat": [opus_zdr]    # user-created / invited room ID (trusted cloud works identically!)
  "#medical:mindroom.chat": [local]      # room alias
```

**Load-time validation (`Config`):**
- Keys validated with `names_room` (same as `room_models`). Reject duplicate/conflicting entries resolving to the same room (e.g., both room key and its `#alias` / `!room_id` if resolvable).
- Values must be non-empty lists of unique, configured **base model aliases** from `config.models` (reject `@level` suffixes; reasoning levels like `local@high` inherit permission from their base alias `local`).
- Load-time cross-check: reject configs where `room_models[r]` or `room_thread_summary_models[r]` (resolved base alias) falls outside `room_allowed_models[r]`.

#### B. Global service & non-LLM judgment opt-in (`allow_in_locked_rooms`)

**Default is `False` everywhere** (nothing trusted by default — neither cloud nor local). Operators explicitly authorize any global service or non-LLM judgment they trust for locked rooms:

```yaml
memory:
  embedder:
    provider: openai
    allow_in_locked_rooms: true          # default: False (even for sentence_transformers)
    config:
      host: http://127.0.0.1:8080/v1
      model: embeddinggemma-2

reranker:
  provider: cohere
  url: http://127.0.0.1:7997/v2/rerank
  model: BAAI/bge-reranker-v2-m3
  allow_in_locked_rooms: true            # default: False

judgments:
  default:
    provider: typesafe
    allow_in_locked_rooms: false         # default: False (set true if operator trusts this backend)

voice:
  stt:
    provider: openai
    host: http://127.0.0.1:10301
    model: whisper-1
    allow_in_locked_rooms: true          # on SpeechServiceConfig; default: False
```

Exact schema placement:
1. `_MemoryEmbedderConfig` (`src/mindroom/config/memory.py`): `allow_in_locked_rooms: bool = False`.
2. `KnowledgeRerankerConfig` (`src/mindroom/config/knowledge.py`): `allow_in_locked_rooms: bool = False`.
3. `_ProbabilityBackendConfig` (`src/mindroom/config/judgment.py`): `allow_in_locked_rooms: bool = False` — inherited automatically by `TypeSafeJudgmentConfig`, `OpenAIDecisionsJudgmentConfig`, `_TypeSafeRerankerConfig`, and `_OpenAIDecisionsRerankerConfig`!
4. `SpeechServiceConfig` (`src/mindroom/config/voice.py`): `allow_in_locked_rooms: bool = False` — used by `voice.stt` (voice messages, dictation, and call transcripts) and `CascadedCallProfile.{stt,tts}`.
5. `custom_tools/matrix_voice_message.py` tool config override: `allow_in_locked_rooms: bool = False`, bound strictly to an explicitly configured base URL / endpoint (refuses silent OpenRouter fallback when locked).

### 2.2 Matrix Room State (`io.mindroom.room_settings`)

- Event type: `io.mindroom.room_settings`
- State key: `"allowed_models"`
- Content:
  - Locked: `{"value": ["local", "local-fast"]}` (JSON array of unique non-blank base model alias strings, preserving order)
  - Cleared: `{}`
- Power level: same as other `io.mindroom.room_settings` keys (room moderators/admins).
- **Cache & sentinel model (`src/mindroom/room_settings.py`):**
  - Introduce a dedicated `_Malformed` sentinel distinct from `None` (absent 404 or `{}`) so malformed non-empty content (e.g., `{"value": []}`, `{"value": "bad"}`, non-string items, `@level` items) is cached as **malformed** and forces **fail-closed** (`RoomModelPolicy(..., fail_closed_reason=...)`), NEVER silently treated as unlocked.
  - Make `legacy_filename` and `legacy_field` optional on `RoomSetting` so `ALLOWED_MODELS` does not touch legacy override files.
  - Track `read_at_least_once: bool` explicitly (distinct from `_UNCONFIRMED`, which live `observe_room_settings_event` uses on purpose so a live lock event is honored immediately rather than treated as unread!).
  - On expired state after sync loss or a homeserver 5xx/timeout before any successful read, `SettingRead` exposes the unverified failure so policy resolution fails closed.

### 2.3 Chat Commands (`!room_model`)

Extend `src/mindroom/commands/room_model_commands.py` (admin-only writes; anyone can inspect; **always works without inference even in a fail-closed room**):
- `!room_model lock` (no arguments) — locks to the room's current resolved default model (the 1-click case).
- `!room_model lock <model> [model2 ...]` — sets Matrix `allowed_models`. Rejects unknown aliases, `@level` suffixes, or any model outside the room's YAML `room_allowed_models` ceiling. Emits a concise summary of active/skipped services plus the external-tools caveat if any room agent carries external tools.
- `!room_model unlock` — sends `{}` for Matrix `allowed_models`. If YAML `room_allowed_models` is set, explicitly states that the YAML ceiling remains active.
- `!room_model` / `!room_model status` — displays default model, active model lock (YAML ceiling + Matrix state + effective models), service status summary, and fail-closed reason if any.

Existing `!model <name>` and `!room_model <name>` reject choices outside `allowed_models` with a clear message listing permitted models.

### 2.4 MindRoom Chat UI & Model Catalog Contract (Phase 2)

Extend `io.mindroom.models.response` (`src/mindroom/model_catalog_receiver.py`) additively (version `1`, capability `"room_model_lock"`):

```json
"room_policy": {
  "locked": true,
  "fail_closed": false,
  "fail_closed_reason": null,
  "allowed_models": ["local"],
  "config_allowed_models": ["local", "local-fast"],
  "matrix_allowed_models": ["local"],
  "primary_redirect_model": "local",
  "services": {
    "embedder": { "status": "allowed" },
    "reranker": { "status": "skipped" },
    "stt": { "status": "allowed" },
    "judgments_default": { "status": "abstained" }
  },
  "external_tool_agents": ["assistant"]
}
```

- **Source state and errors:** `config_allowed_models` and `matrix_allowed_models` are `null` when the source did not supply an allowlist. Malformed Matrix content is not echoed, and stale aliases are reported only if they match the model alias syntax. `fail_closed_reason` is a fixed safe explanation when fail-closed and `null` otherwise.
- **No host leakage to non-admins:** `services` never contains endpoints. A proven room admin receives an optional `host` field on each model with a configured endpoint, containing only its hostname and optional port. Omit the field for everyone else. The catalog revision hashes the model entries visible to the requester.
- **Definition of `external_tool_agents`:** room agents carrying any non-AI external/network/host tool (`shell`, `browser`, `website`, `serper`, `mcp_*`, `desktop`, `google_*`, `github`, `slack`, `atlassian`, `email_*`, `homeassistant`, `tailnet_ssh`, etc.). Exclude Matrix, shared memory, skill, and internal tools; include standalone memory integrations such as `mem0` and `zep` that make external calls.
- **UI naming:** call the badge **"Model lock"** (e.g. `🔒 Model lock: local`), not "private", and show the external-tools warning beside activation.
- **Picker filtering:** thread and room model pickers filter selectable entries to `room_policy.allowed_models` when locked.

---

## 3. Policy Resolution & Fail-Closed Semantics

Introduce `src/mindroom/room_model_policy.py`:

```python
@dataclass(frozen=True, slots=True)
class RoomModelPolicy:
    room_id: str
    allowed_models: tuple[str, ...]      # valid configured base aliases; empty when fail-closed
    fail_closed_reason: str | None = None

    @property
    def is_fail_closed(self) -> bool:
        return self.fail_closed_reason is not None or not self.allowed_models

    def allows_model(self, model_ref: str) -> bool:
        base_name = split_model_reference(model_ref)[0]
        return not self.is_fail_closed and base_name in self.allowed_models
```

Global service permissions (`embedder`, `reranker`, `stt`, `tts`, probability judgments) are **not** duplicated on `RoomModelPolicy` — helper functions (`policy_allows_embedder(config, policy)`, etc.) read global config live whenever `policy` is active.

### Resolution Algorithm (`resolve_room_model_policy(config, runtime_paths, room_id) -> RoomModelPolicy | None`)

1. Read YAML ceiling: `yaml_list = resolve_room_scoped_value(config.room_allowed_models, room_id, runtime_paths)`.
2. Read Matrix state (`ALLOWED_MODELS` from `room_settings.py`):
   - **Malformed sentinel** → fail-closed `RoomModelPolicy(room_id, (), fail_closed_reason="Malformed room allowed_models state")`.
   - **Never read successfully & read failed** (or expired after sync loss with failed refresh) → fail-closed `RoomModelPolicy(room_id, (), fail_closed_reason="Could not verify room model lock state from homeserver")`.
   - **Confirmed absent (404 / `{}`)** → `matrix_list = None`.
   - **Present (from confirmed read or live `observe_room_settings_event`)** → `matrix_list`.
3. Combine YAML and Matrix:
   - Neither present → return `None` (unlocked).
   - YAML only → `effective = tuple(yaml_list)`.
   - Matrix only → `effective = tuple(m for m in matrix_list if m in config.models)`.
   - Both present → `yaml_set = set(yaml_list)`; `effective = tuple(m for m in matrix_list if m in yaml_set and m in config.models)`.
4. **Fail-closed check:** if either YAML or Matrix declared a lock and `effective` is empty (all aliases stale/removed, or empty YAML ∩ Matrix), return fail-closed `RoomModelPolicy`. **Never silently unlock.** Partial stale aliases keep the valid subset and log one warning per `(storage_root, room_id, alias)`.
5. **Redirect target (`redirect_model_for_policy(config, runtime_paths, room_id, policy)`):**
   - Prefer the room's resolved default model (`io.mindroom.room_settings` `model` or `config.room_models[room_id]`) if it is in `policy.allowed_models`; otherwise `policy.allowed_models[0]`. Checkbox order in a multi-select never silently overrides an explicit room default.
6. **Multi-room composition (`resolve_origin_rooms_policy(config, runtime_paths, origin_room_ids)`):**
   - Delegations, workflows, scheduled turns, and cross-room handoffs store `origin_room_ids: tuple[str, ...]` (never stale alias snapshots) and resolve live by intersecting `resolve_room_model_policy` across all origin rooms (`intersect_policies`). Empty intersection → fail-closed.

---

## 4. Subsystem Behavior Matrix

Core LLM rule:
- **Explicit user/tool choices** (`!model`, `io.mindroom.thread_model`, `io.mindroom.model_selection`, `run_subagent(model=...)`) → **rejected** if outside `allowed_models`.
- **Inherited / background choices** (agent/team/router/compaction/titles/voice-normalizer/call-notes/listening/topic) → kept if in `allowed_models`, else **redirected to `redirect_model_for_policy(...)`**.
- **Automatic fallbacks** (`models.<x>.fallbacks`, `budgets.fallback_model`, `cold_cache`) → **never** step outside `allowed_models`.
- **Judgments** → **abstain when disallowed** (never auto-substitute a local LLM).

| # | Subsystem | Files | Behavior when locked |
|---|---|---|---|
| 1 | **Main agent/team/router reply** | `turn_model.py` | Fail-closed aborts turn with clear notice. Stale saved thread override outside `allowed_models` redirects with warning; new explicit choices rejected. Inherited room/agent/team/router model outside `allowed_models` redirects to room redirect target. |
| 2 | **Provider fallbacks** | `providers/registry.py` | Filter `fallback_chain` and re-check `allow_fallback` against active policy; never fail over to a disallowed model. |
| 3 | **Budget fallback** | `turn_model.py`, `budgets/monitor.py` | If `budgets.fallback_model` is disallowed, fail closed with a clear budget/lock notice instead of swapping. |
| 4 | **Thread auto-titles & passive titling** | `thread_summary/generation.py`, `automatic.py` | Enter room policy scope; redirect summary model if disallowed; skip if fail-closed. |
| 5 | **Text compaction** | `history/policy.py`, `compaction.py`, `manual.py` | Redirect disallowed `compaction.model`; drop disallowed `compaction.fallback_model`. |
| 6 | **Ad-hoc team mode selection** | `teams/formation.py` | Pass `room_id`; abstain on disallowed `router_judgment` and redirect `config.router.model` under lock. |
| 7 | **All Judgments** (`router`, `participation`, `mid_turn`, `cold_cache`, `contacts`, trigger `triage`) | `config/judgment_resolution.py`, `judgment/evaluator.py`, `reactive_triggers/triage.py` | Allowed iff `LLMJudgmentConfig` with allowed model OR probability backend with `allow_in_locked_rooms=True`. Otherwise **abstain** (return `None` / unconfigured): deterministic fallback for router/participation/mid_turn; skip `cold_cache` (also skip `cold_cache` if `cheap_model` disallowed); fail-closed for `contacts` and trigger `triage`. |
| 8 | **Memory: file backend** | `memory/_file_backend.py`, `memory/auto_flush.py`, `custom_tools/memory.py` | **Reads:** semantic search if `memory.embedder.allow_in_locked_rooms=True` (skipping reranker unless allowed), else automatic `_keyword_results` fallback (zero embedder calls). **Writes:** `memory` tool writes (`add`/`update`/`delete`) refused in locked rooms; `auto_flush` checks room lock via Matrix state reader callback — advances watermark past confirmed-locked turns without flushing (so unlocking later never backfills private history), and **defers** (retries later) on transient read errors. |
| 9 | **Memory: `mem0` backend** | `memory/_mem0_backend.py`, `memory/functions.py` | **Writes** skipped/refused in locked rooms. **Reads** gated *before* invoking Mem0's client (since Mem0 constructs its own embedder) and skipped unless `memory.embedder.allow_in_locked_rooms=True`. |
| 10 | **Knowledge search & reranking** | `knowledge/vector_store.py`, `index_reader.py`, `rerank.py`, `retrieval.py` | If `memory.embedder.allow_in_locked_rooms=True`: normal hybrid search (skipping reranker unless `reranker.allow_in_locked_rooms=True`). Otherwise: new `KnowledgeCollection.search_keyword_only` FTS5-only path (zero embedder or reranker calls). |
| 11 | **Knowledge graph** | `knowledge_graph/ingestion.py` | Skip episode ingestion for locked rooms (and stamp/advance past locked runs so unlocking does not backfill). |
| 12 | **Thread exports & dreaming** | `thread_export/policy.py`, `workspace_sync.py`, `automations/dreaming.py` | `target_accepts_room` excludes confirmed-locked rooms (retracts existing exports on confirmed lock; skips without retracting on transient read error). `automations/dreaming.py` additionally checks each room directory against active room locks before reading, eliminating any race before retraction finishes. |
| 13 | **Skill learning** | `skill_learning/runner.py` | Disabled for conversations in locked rooms (prevents writing private facts into shared workspace skills). |
| 14 | **Voice messages & dictation** | `voice/handler.py`, `api/dictation.py` | If `voice.stt.allow_in_locked_rooms=True`: run STT, redirect `voice.intelligence.model` if disallowed. Otherwise: voice messages fall back to `prepare_raw_voice_fallback_message` (raw audio to allowed model or refusal); room dictation returns HTTP 403. |
| 15 | **Voice calls & transcripts** | `matrix_rtc/call_manager.py`, `call_origin.py`, `transcript.py`, `call_transcripts/` | `realtime` and `live` profiles refused in locked rooms; `cascaded` requires both `stt.allow_in_locked_rooms` and `tts.allow_in_locked_rooms` (and LLM follows `allowed_models`). Check **both** call room and `CallOrigin.room_id` before building call briefs. Disable `CallTranscript` workspace/memory writes in locked rooms. If a room becomes locked while a call is active, tear down the call if its backend is no longer permitted. `calls.transcripts` requires `voice.stt.allow_in_locked_rooms` and redirects `notes_model`. |
| 16 | **Dedicated AI-service tools** | `tool_system/declarations.py`, `tools/{openai,gemini,groq,eleven_labs,cartesia,claude_agent,fal,replicate,lumalabs,modelslabs}.py`, `custom_tools/matrix_voice_message.py`, `agent_tool_calls.py` | Mark dedicated AI-service tools with `ai_service_tool=True` in `ToolMetadata`; `agent_tool_calls.py` refuses them in locked rooms with a clear error. `matrix_voice_message` requires `allow_in_locked_rooms=True` AND an explicit configured endpoint (refuses silent OpenRouter fallback). |
| 17 | **Cross-room Matrix reads & sends** | `custom_tools/matrix_message.py`, `matrix_conversation_operations.py`, `matrix_room.py`, `matrix_api.py`, `tool_system/attachment_helpers.py` | **Inbound read guard:** reading room `X` (`matrix_message read`, `matrix_room`, `matrix_api_read`) is refused if `X` is locked and the current scope is not a subset of `X`'s policy (prevents cloud rooms from reading locked rooms). **Outbound send guard:** sending/dispatching from a locked room to another room `Y` is refused unless `Y`'s policy is at least as restrictive (`Y_allowed ⊆ current_allowed`). |
| 18 | **Fork prefixes** | `conversation_resolver.py::_with_fork_prefix` | Omit parent history from any locked room whose policy is stricter than the destination room's policy. |
| 19 | **Reactive triggers** | `reactive_triggers/service.py`, `triage.py`, `dispatch.py` | Triage runs under watched room's policy (abstaining/fail-closed if judge disallowed). Cross-room delivery (`target.room_id != source_room_id`) from a locked room is **blocked** unless `target_policy ⊆ source_policy` (because `dispatch.py` posts locked text as a visible Matrix message before the target turn runs). |
| 20 | **Subagents, workflows, listening, scheduler** | `delegation/lifecycle.py`, `workflow_runs/`, `listening/`, `scheduling/runtime.py`, `automations/runner.py` | Store `origin_room_ids` and resolve/intersect policies live at execution time (including inside detached `Context()` tasks). Reject explicit `run_subagent(model=X)` if disallowed; redirect inherited defaults. Listening blocks memory writes. |
| 21 | **Room topic generation** | `topic_generator.py` | Redirect to room redirect target when locked (skip if fail-closed). |

---

## 5. Three-State Fail-Closed Enforcement Architecture

### 5.1 Three-State ContextVar (`src/mindroom/room_model_policy.py`)

```python
class _PolicyState(Enum):
    UNSCOPED = "unscoped"
    UNLOCKED = "unlocked"

type ActiveRoomPolicy = RoomModelPolicy | Literal[_PolicyState.UNSCOPED, _PolicyState.UNLOCKED]

_ACTIVE_ROOM_MODEL_POLICY: ContextVar[ActiveRoomPolicy] = ContextVar(
    "active_room_model_policy",
    default=_PolicyState.UNSCOPED,
)
```

- `UNSCOPED` (default): no room policy check has occurred on this execution path yet.
- `UNLOCKED`: explicitly verified unlocked for the room(s) in scope.
- `RoomModelPolicy`: active lock (either valid allowlist or fail-closed).
- `room_model_policy_scope(policy: RoomModelPolicy | None)`:
  - Entering with `None` sets `UNLOCKED` only when outer is `UNSCOPED` or `UNLOCKED`; if outer is already a `RoomModelPolicy`, **keeps the outer lock** (monotonic: scopes can only narrow, never widen!).
  - Entering with a `RoomModelPolicy` intersects with any outer `RoomModelPolicy`.
- **Detached `Context()` tasks & cross-process boundaries:**
  - Every detached background task (`bot.py`, `response_lifecycle.py`, `scheduling/runtime.py`, `delegation/`, `workflow_runs/`, `thread_summary/automatic.py`) explicitly carries `origin_room_ids` and re-enters `room_model_policy_scope(resolve_origin_rooms_policy(...))` on execution.
  - Worker-routed tool calls carry the active lock state in the execution lease (and AI-service tools / Matrix tools already run in the primary process).
- **Strict-scope guard for tests:** a `require_scoped_outbound_ai: ContextVar[bool]` test flag (enabled by the canary suite) turns any `UNSCOPED` outbound AI call from a room-triggered path into an immediate `RoomModelPolicyViolation` — catching forgotten scopes deterministically!

### 5.2 Outbound Choke Points

All choke points check `_ACTIVE_ROOM_MODEL_POLICY` immediately before network/client I/O and raise `RoomModelPolicyViolation` (never swallowed by provider fallbacks or retries):

1. **LLM Providers (`src/mindroom/providers/registry.py`)**: `build_model_provider` + request-time `_policy_guard_stage` in `_build_single_provider` + `fallback_chain` / `allow_fallback` filter.
2. **Judgments (`src/mindroom/judgment/evaluator.py`)**: `_probability_client` refuses construction/calls under an active lock unless `settings.allow_in_locked_rooms=True`; LLM judgments pass through choke point #1.
3. **Embeddings (`src/mindroom/embeddings/factory.py` & `embeddings/base.py` & `memory/_mem0_backend.py`)**: refuse `aembed`/`embed_texts` and Mem0 client invocation under an active lock unless `config.memory.embedder.allow_in_locked_rooms=True`.
4. **Reranker (`src/mindroom/knowledge/rerank.py` & `knowledge/retrieval.py`)**: refuse/skip reranking under an active lock unless `config.reranker.allow_in_locked_rooms=True`.
5. **Speech & Calls (`src/mindroom/voice/handler.py`, `matrix_rtc/call_manager.py`, `custom_tools/matrix_voice_message.py`)**: enforce `allow_in_locked_rooms` on `SpeechServiceConfig` and `matrix_voice_message`, refuse `realtime`/`live` calls under any lock.
6. **AI-service tools (`src/mindroom/agent_tool_calls.py`)**: refuse `ToolMetadata.ai_service_tool=True` under any lock.

---

## 6. Testing Strategy

1. **Zero-Request Canary Invariant Suite (`tests/test_room_model_lock_canary.py`)**:
   - Local mock HTTP server A = forbidden endpoints (cloud LLM, provider fallback, `budgets.fallback_model`, `typesafe`/`openai_decisions` judge, OpenAI embedder, Cohere reranker, OpenAI STT, OpenRouter TTS).
   - Local mock HTTP server B = allowed model endpoint.
   - Enable `require_scoped_outbound_ai=True` and exercise all subsystems (normal reply, allowed model 500 error triggering fallback, over-budget user, auto-title, passive titling, compaction, all 6 judgment sites, ad-hoc team mode, file memory recall + write, knowledge FTS search, voice message, subagent spawn + explicit disallowed model, reactive trigger triage + cross-room fire, `auto_flush`, `thread_export`, `dreaming`, `skill_learning`, cross-room `matrix_message` read/send, AI-service tool call).
   - **Assertions:**
     1. Forbidden mock server A receives **strictly 0 HTTP requests**.
     2. Allowed mock server B receives **≥ 1 successful HTTP request** (proving the lock didn't trivially break everything).
     3. **0 forbidden workspace writes** (`memory/`, `skills/`, `thread_exports/`) and **0 forbidden cross-room Matrix messages**.
     4. **0 `UNSCOPED` violations** across all room-triggered paths (including detached tasks).
2. **Unit & Integration Suites**:
   - `tests/test_room_model_policy.py`: YAML validation, conflicting room keys, `room_models` vs `room_allowed_models` validation, `RoomSetting` malformed/cold-start/live-event states, intersection, fail-closed, `@level` matching, nothing-trusted-by-default.
   - `tests/test_room_model_lock_enforcement.py`: turn/team/router/compaction/summary/judgment/budget/fallback/detached-task enforcement.
   - `tests/test_room_model_lock_services.py`: embedder, keyword-only FTS knowledge search, reranker, voice STT/dictation, calls + mid-call lock teardown, AI-service tools + `matrix_voice_message` OpenRouter guard.
   - `tests/test_room_model_lock_isolation.py`: `auto_flush` watermark skip + deferred read error + unlock-does-not-backfill, `mem0`, `knowledge_graph`, `thread_export` retraction + `dreaming` gate, `skill_learning`, cross-room reads/sends, fork prefixes, reactive triggers, delegations/workflows.
   - Command & catalog tests: `!room_model lock` (0-arg & N-arg), `unlock`, `status`, fail-closed command access, `!model` rejection, `io.mindroom.models.response` `room_policy` & non-admin URL redaction.

---

## 7. Phasing

1. **Phase 1 — Backend PR (`mindroom`, branch `feat/room-model-lock`)**: Complete backend enforcement, config schema, Matrix state, commands, model catalog protocol, docs, canary suite, and live throwaway verification.
2. **Phase 2 — Client PR (`mindroom-chat`)**: Room Settings › MindRoom **Model lock** UI, admin provider/host visibility, external-tools warning banner, filtered model pickers, room header lock badge, vitest + Playwright e2e + screenshots.
