# Room Model Lock & Privacy Fence Design

**Date:** 2026-11-29  
**Status:** Draft (pending design review by Astra and Opus)  
**Target repos:** `mindroom` (backend, Phase 1), `mindroom-chat` (client UI, Phase 2)

---

## 1. Problem & Intent

In MindRoom today, setting a room model (`room_models`, `!room_model`, or Room Settings › MindRoom › **Model**) only governs the main chat turn (agent/team reply, router LLM, listening, and subagent defaults). A room configured to use a local model still silently sends room content to cloud endpoints through more than a dozen other pathways:

- **Default-on pathways:** automatic thread titles/summaries (`defaults.thread_summary_model` ignores `room_models` and `!room_model`), and `mem0` embeddings (`memory.embedder` defaults to OpenAI `text-embedding-3-small`).
- **Config-triggered pathways:** centralized `judgments:` (`typesafe`, `openai_decisions`, or cloud `llm` for router, participation, mid-turn, cold-cache, contacts, and reactive trigger triage), explicit `compaction.model`/`fallback_model`, `models.<x>.fallbacks`, `budgets.fallback_model`, `cold_cache` switches to `cheap_model`, ad-hoc team mode selection (hardcoded `"default"`), `memory.auto_flush` (uses the agent's authored model), `knowledge_graph.model`, `reranker:` (Cohere/TypeSafe/OpenAI Decisions/Vertex), `voice.stt`, `voice.intelligence.model`, `calls.transcripts.notes_model`, `calls.profiles`, `skill_learning.model`, `!model`, and `run_subagent(model=...)`.
- **Indirect cross-room exits:** memories written from a private room (via `memory.auto_flush`, `mem0`, or the `memory` tool) and later recalled in a cloud room; workspace `thread_exports` read by cloud `dreaming` or `prompt_curation` automations; reactive triggers watching a private room and firing into a cloud room.

### Intended Outcome

Give operators and room admins a single, hard-to-misconfigure privacy fence for any Matrix room:

> *"In this room, MindRoom may only send room content to these specific model(s) (and explicitly opted-in self-hosted services) — never silently leak to any other model or cloud AI service, and never persist room content into cross-room memory or thread exports."*

### Explicit Scope & Non-Goals (v1)

- **In scope (v1):**
  - Every LLM call, judgment backend, embedder, reranker, and speech/call service triggered by room data.
  - Cross-room MindRoom persistence leaks: shared memory writes (`auto_flush`, `mem0`, `memory` tool writes), `knowledge_graph` ingestion, workspace `thread_exports`, and cross-room reactive trigger propagation.
  - Fail-closed enforcement at outbound choke points so future features cannot silently bypass the lock.
  - Both YAML config (operator hard ceiling) and Matrix room state / chat commands / MindRoom Chat UI.
- **Explicit non-goals (v1):**
  - **General agent tools (`shell`, `browser`, `website`, `serper`, `openai_media`, etc.)** remain governed by each agent's configured tool list. Room Settings surfaces a clear warning naming any agent in the room that has external/network tools, rather than breaking local coding/assistant workflows. (Strict tool air-gap can layer on later if needed.)
  - **Historical disclosures:** locking a room constrains MindRoom processing from activation onward (plus retracts workspace thread exports on the next sync pass). It cannot un-send prior cloud API calls or purge previously extracted memories.
  - **Outside MindRoom:** cannot control Matrix federation, other bots in the room, or human participants copying messages.

---

## 2. User-Facing Interface

Core principle: **separate model preference ("what should reply by default?") from model permission ("what is allowed to see this room's data?").**

### 2.1 YAML Configuration

#### A. Per-room model allowlist (`room_allowed_models`)

Add a top-level `room_allowed_models: dict[str, list[str]]` alongside `room_models` and `room_thread_summary_models` in `src/mindroom/config/main.py`:

```yaml
room_allowed_models:
  private: [local, local-fast]           # managed room key
  "!abc123:mindroom.chat": [local]       # user-created / invited room ID
  "#medical:mindroom.chat": [local]      # room alias
```

**Why top-level `room_allowed_models` instead of `rooms.<key>.allowed_models`:**
- `rooms:` only defines MindRoom-managed rooms; `room_models` and `room_thread_summary_models` already live at top level specifically so operators can target managed room keys, `#alias:server`, **and** user-created `!room_id` rooms via `resolve_room_scoped_value`.
- Keeping one canonical YAML location avoids duplicating schema between `rooms.<key>` and a top-level map.

**Validation rules (`Config`):**
- Keys validated with `names_room` (identical to `room_models`).
- Values must be non-empty lists of unique, configured **base model aliases** from `config.models` (no `@level` suffix; reasoning levels like `local@high` inherit permission from their base alias `local`).
- Order is significant: `allowed_models[0]` is the room's **primary fallback model** for redirected calls.

#### B. Global non-LLM service opt-in (`allow_in_locked_rooms`)

MindRoom cannot infer locality from `provider: openai` because self-hosted services (e.g., `llama.local` embedder, LAN Whisper STT, local Kokoro TTS) legitimately use `provider: openai` with a LAN `host`. Moreover, vector stores (`memory.embedder`) cannot be swapped per room because each index uses one vector space.

Instead, operators mark trusted self-hosted global services **once** in `config.yaml`:

```yaml
memory:
  embedder:
    provider: openai
    allow_in_locked_rooms: true          # default: True for sentence_transformers, False otherwise
    config:
      host: http://llama.local/v1
      model: embeddinggemma-2

reranker:
  provider: cohere
  url: http://infinity.local/v2/rerank
  model: BAAI/bge-reranker-v2-m3
  allow_in_locked_rooms: true            # default: True for sentence_transformers, False otherwise

voice:
  stt:
    provider: openai
    host: http://192.168.1.5:10301
    model: whisper-1
    allow_in_locked_rooms: true          # inherited from SpeechServiceConfig; default: False
```

Exact schema placement:
1. `_MemoryEmbedderConfig` (`src/mindroom/config/memory.py`): `allow_in_locked_rooms: bool | None = None` — effective value is `True` when `provider == "sentence_transformers"` and unset, else `bool(value)`. (Explicit `false` even on `sentence_transformers` is respected.)
2. `KnowledgeRerankerConfig` (`src/mindroom/config/knowledge.py`): `allow_in_locked_rooms: bool | None = None` — same default rule (`True` for `sentence_transformers`, `False` for `cohere`/`vertex_ai`). `_TypeSafeRerankerConfig` and `_OpenAIDecisionsRerankerConfig` do **not** accept `allow_in_locked_rooms` because they are fixed third-party cloud endpoints.
3. `SpeechServiceConfig` (`src/mindroom/config/voice.py`): `allow_in_locked_rooms: bool = False`. Because `VoiceSTTConfig` inherits from `SpeechServiceConfig`, this single field cleanly covers `voice.stt` (voice messages, `calls.transcripts`, room composer dictation) **and** `calls.profiles.<name>.{stt,tts}` on `CascadedCallProfile`.
4. `custom_tools/matrix_voice_message.py` tool config override: `allow_in_locked_rooms: bool = False` (so self-hosted Kokoro TTS can opt in without allowing OpenAI TTS).

### 2.2 Matrix Room State (`io.mindroom.room_settings`)

- Event type: `io.mindroom.room_settings`
- State key: `"allowed_models"`
- Content:
  - Locked: `{"value": ["local", "local-fast"]}` (JSON array of unique non-blank base model alias strings, preserving order)
  - Cleared: `{}`
- Power level: same as other `io.mindroom.room_settings` keys (room moderators/admins).
- Managed by `src/mindroom/room_settings.py` by generalizing `RoomSetting[T]` from `T: str` to `T: str | tuple[str, ...]` (still immutable/hashable), reusing the exact existing numbered-read/write/sync-confirmation machinery (`_Copy`, `refresh_room_settings`, `_known`).
- **Malformed non-empty state event** (e.g., `{"value": []}` or `{"value": "not-a-list"}` or non-string elements when content is not `{}`): treated as **fail-closed locked** (`allowed_models=()`, logged at warning), NEVER silently treated as unlocked! Only an absent event (404 `StateFailure.MISSING`) or `{}` means "no Matrix lock".

### 2.3 Chat Commands (`!room_model`)

Extend `src/mindroom/commands/room_model_commands.py` (admin-only for writes, anyone can inspect):
- `!room_model lock <model> [model2 ...]` — sets Matrix `allowed_models`. Rejects unknown aliases, `@level` suffixes, empty args, or any model outside the room's YAML `room_allowed_models` ceiling.
- `!room_model unlock` — sends `{}` for Matrix `allowed_models`. If YAML `room_allowed_models` is set, clearly reports that the YAML ceiling remains active.
- `!room_model` / `!room_model status` — shows both current default model and active lock (including YAML ceiling, effective allowed models, and which non-LLM services are allowed vs skipped).

Existing `!model <name>` and `!room_model <name>` continue working as preference selectors **inside** the active `allowed_models`, and immediately reject any choice outside `allowed_models` with a clear error listing the permitted models.

### 2.4 MindRoom Chat UI & Model Catalog Contract (Phase 2)

Extend `io.mindroom.models.response` (`src/mindroom/model_catalog_receiver.py`) additively (version stays `1`, new capability `"room_model_lock"`):

```json
"room_policy": {
  "locked": true,
  "fail_closed": false,
  "allowed_models": ["local", "local-fast"],
  "config_allowed_models": ["local", "local-fast"],
  "matrix_allowed_models": ["local"],
  "services": {
    "embedder": { "status": "allowed", "detail": "embeddinggemma-2 (http://llama.local/v1)" },
    "reranker": { "status": "skipped", "detail": "typesafe" },
    "stt": { "status": "allowed", "detail": "whisper-1 (http://192.168.1.5:10301)" },
    "judgments_default": { "status": "redirected", "target": "local" }
  },
  "external_tool_agents": ["mindroom_dev"]
}
```

Client UI (`mindroom-chat`):
1. **Room Settings › MindRoom › Privacy & Model Lock**:
   - Multi-select model allowlist backed by `io.mindroom.room_settings` (`allowed_models`). One click locks to a single model; optional checkboxes allow additional local models.
   - Models outside `config_allowed_models` are disabled with an explanation ("restricted by server config").
   - Live impact preview showing which models, endpoints, and services stay active vs redirected vs disabled, plus an informational warning banner if `external_tool_agents` is non-empty ("Agents with external tools like `shell`/`browser` can still access external services via those tools").
2. **Thread & Room model pickers**: filter selectable models to `room_policy.allowed_models` when locked (and disable switching if only 1 model is allowed or `fail_closed`).
3. **Room header / composer indicator**: subtle `🔒 local` (or `🔒 2 models`) pill when locked; error pill if `fail_closed`.

---

## 3. Policy Resolution & Fail-Closed Semantics

Introduce `src/mindroom/room_model_policy.py` with a frozen dataclass:

```python
@dataclass(frozen=True, slots=True)
class RoomModelPolicy:
    room_id: str
    allowed_models: tuple[str, ...]      # valid configured base aliases, ordered; empty when fail-closed
    fail_closed_reason: str | None = None
    embedder_allowed: bool = False
    reranker_allowed: bool = False
    stt_allowed: bool = False
    tts_tool_allowed: bool = False

    @property
    def primary_model(self) -> str | None:
        return self.allowed_models[0] if self.allowed_models else None

    def allows_model(self, model_ref: str) -> bool:
        base_name = split_model_reference(model_ref)[0]
        return self.fail_closed_reason is None and base_name in self.allowed_models
```

### Resolution Algorithm (`resolve_room_model_policy(config, runtime_paths, room_id) -> RoomModelPolicy | None`)

1. Read YAML ceiling: `yaml_list = resolve_room_scoped_value(config.room_allowed_models, room_id, runtime_paths)`.
2. Read Matrix state (`ALLOWED_MODELS` copy from `room_settings.py`, refreshed via `refresh_room_settings` before dispatch):
   - **Confirmed absent (404 / `{}`)** → `matrix_state = None`.
   - **Confirmed malformed non-empty state** → return fail-closed `RoomModelPolicy(room_id, (), fail_closed_reason="Malformed room allowed_models state")`.
   - **Unconfirmed read error** (homeserver 5xx / timeout on a room with no prior confirmed copy) → return fail-closed `RoomModelPolicy(room_id, (), fail_closed_reason="Could not verify room model lock state from homeserver")`. (If a prior confirmed copy exists in `_known`, keep using it across transient read failures.)
3. Combine YAML and Matrix restrictions:
   - Neither present → return `None` (room is unlocked; zero behavior change).
   - YAML only → `effective = tuple(yaml_list)`.
   - Matrix only → `effective = tuple(m for m in matrix_list if m in config.models)`.
   - Both present → `yaml_set = set(yaml_list)`; `effective = tuple(m for m in matrix_list if m in yaml_set and m in config.models)`.
4. **Fail-closed check (critical):**
   - If either YAML or Matrix declared a lock, and `effective` is **empty** (e.g., all listed aliases were renamed/removed from `config.models`, or YAML ∩ Matrix is empty) → return fail-closed `RoomModelPolicy(room_id, (), fail_closed_reason=...)`. **Never silently unlock.**
   - If *some* Matrix aliases are stale but at least one valid alias remains, keep the valid subset and log one warning per `(storage_root, room_id, stale_alias)`.
5. **Policy composition (`intersect_policies(a, b)`):**
   - Used when a turn crosses rooms or persists across restarts (delegated subagents, reactive triggers, continuations).
   - `None ∩ P = P`; `P1 ∩ P2` intersects `allowed_models` (preserving `P1` order) and ANDs service flags (`embedder_allowed`, `reranker_allowed`, `stt_allowed`, `tts_tool_allowed`). Empty intersection → fail-closed.

---

## 4. Subsystem Behavior Matrix

One clean rule governs LLM selection across all call sites:
- **Explicit user/tool choices** (`!model`, `io.mindroom.thread_model`, `io.mindroom.model_selection`, `run_subagent(model=...)`) → **rejected** if outside `allowed_models`.
- **Inherited / background choices** (agent/team/router/compaction/titles/voice-normalizer/call-notes/auto-flush/listening/skill-learning) → kept if in `allowed_models`, else **redirected to `policy.primary_model`**.
- **Automatic fallbacks** (`models.<x>.fallbacks`, `budgets.fallback_model`, `cold_cache`) → **never** step outside `allowed_models`.

| # | Subsystem | Files | Behavior when room is locked (`policy` active) |
|---|---|---|---|
| 1 | **Main agent/team/router reply** | `turn_model.py` (`resolve_turn_model`, `resolve_team_turn_models`, `resolve_inherited_model`) | If `fail_closed`, abort turn with clear notice. Explicit/thread model outside `allowed_models`: reject (for new explicit choices) or redirect stale saved thread override to `primary_model` (logging a warning). Inherited room/agent/team/router model outside `allowed_models`: redirect to `primary_model`. |
| 2 | **Provider fallbacks** | `providers/registry.py` (`build_model_provider`, `fallback_chain`) | Filter `fallback_chain` to models with `policy.allows_model(ref)` AND re-check inside `allow_fallback`. Disallowed fallbacks are skipped; if all allowed models fail, return error cleanly. |
| 3 | **Budget fallback** | `turn_model.py::_budgeted`, `budgets/monitor.py` | If budget cap wants to swap to `budgets.fallback_model` and `not policy.allows_model(fallback)`: do **not** swap — fail closed with a budget-blocked message. |
| 4 | **Thread auto-titles & passive titling** | `thread_summary/generation.py`, `thread_summary/automatic.py` | Resolve summary model as usual; if disallowed, redirect to `primary_model`. If `fail_closed`, skip auto-titling. |
| 5 | **Text compaction** | `history/policy.py`, `history/compaction.py`, `history/manual.py` | Explicit `compaction.model` / `compaction.fallback_model` outside `allowed_models`: redirect `model` to `primary_model` and drop disallowed `fallback_model` (never retry a safeguard refusal on a cloud fallback!). |
| 6 | **Ad-hoc team mode selection** | `teams/formation.py::select_ad_hoc_team_mode` | Replace hardcoded `"default"` with `policy.primary_model` when locked (or use room-resolved model). |
| 7 | **Judgments: `router.judgment`** | `routing.py`, `config/judgment_resolution.py` | If resolved judgment is `LLMJudgmentConfig` with allowed model, run it. If disallowed (`typesafe`, `openai_decisions`, or cloud `llm`), skip pre-filter and fall through to LLM router (which uses allowed model). |
| 8 | **Judgments: `cold_cache`** | `response_runner.py`, `config/judgment_resolution.py` | If `cheap_model` is outside `allowed_models`, skip `cold_cache` entirely (zero judge calls). If `cheap_model` IS allowed, run judge if allowed, else substitute `LLMJudgmentConfig(provider="llm", model=policy.primary_model)`. |
| 9 | **Judgments: `participation`, `mid_turn`, `contacts`, trigger `triage`** | `config/judgment_resolution.py`, `judgment/evaluator.py`, `triggers/` | If resolved judgment is `LLMJudgmentConfig` with allowed model, run it. If disallowed (`typesafe`, `openai_decisions`, or cloud `llm`), substitute `LLMJudgmentConfig(provider="llm", model=policy.primary_model, timeout_seconds=min(settings.timeout_seconds, 10.0))`. If `fail_closed`, abstain / fail closed (do not reply, do not send contact message, do not fire trigger). |
| 10 | **Memory: file backend** | `memory/_file_backend.py`, `memory/auto_flush.py`, `custom_tools/memory.py` | **Reads:** if `policy.embedder_allowed`, run semantic search (skipping reranker unless `policy.reranker_allowed`); otherwise automatically fall back to `_agent_keyword_results` (keyword-only, zero embedder calls). **Writes:** `memory.auto_flush` skips sessions belonging to locked rooms; `memory` tool write actions (`add`/`update`/`delete`) return a clear refusal inside locked rooms. |
| 11 | **Memory: `mem0` backend** | `memory/_mem0_backend.py`, `memory/functions.py` | **Writes:** `store_conversation_memory` and explicit `memory` writes are skipped/refused in locked rooms (prevents cross-room leakage). **Reads:** skipped unless `policy.embedder_allowed` (and `memory.llm` is never invoked for reads). |
| 12 | **Knowledge search & reranking** | `knowledge/index_reader.py`, `knowledge/rerank.py`, `knowledge/utils.py` | If `policy.embedder_allowed`: run normal hybrid search, skipping `reranker` unless `policy.reranker_allowed`. If `not policy.embedder_allowed`: run **keyword/FTS-only** search against the existing SQLite FTS index (zero embedder calls, zero reranker calls). |
| 13 | **Knowledge graph** | `knowledge_graph/ingestion.py` | Skip episode ingestion for turns in locked rooms (prevents both cloud KG extraction and cross-room graph leakage). |
| 14 | **Thread exports & dreaming** | `thread_export/policy.py`, `thread_export/workspace_sync.py` | `target_accepts_room` returns `False` for locked rooms. Locking a previously unlocked room triggers retraction of its workspace export files on the next sync pass (so `dreaming`/`prompt_curation` automations never ingest locked-room threads). |
| 15 | **Voice messages & dictation** | `voice/handler.py`, `api/dictation.py` | If `policy.stt_allowed`: run `voice.stt` normally; redirect `voice.intelligence.model` to `primary_model` if disallowed. If `not policy.stt_allowed`: voice messages skip STT and fall back to `prepare_raw_voice_fallback_message` (sending raw audio to the allowed turn model if multimodal, or a clear refusal if not); composer dictation (`api/dictation.py`, scoped to `room_id`) returns HTTP 403 with a clear message. |
| 16 | **Voice calls & call transcripts** | `matrix_rtc/call_manager.py`, `call_transcripts/` | `realtime` and `live` profiles (OpenAI cloud) are refused in locked rooms. `cascaded` profiles require `stt.allow_in_locked_rooms` AND `tts.allow_in_locked_rooms` (their LLM turn runs under `allowed_models`). `calls.transcripts` requires `voice.stt.allow_in_locked_rooms`; `calls.transcripts.notes_model` redirects to `primary_model` if disallowed. |
| 17 | **Voice-message TTS tool** | `custom_tools/matrix_voice_message.py` | Allowed iff tool override `allow_in_locked_rooms=True`; otherwise returns tool refusal. |
| 18 | **Subagents & workflows** | `delegation/lifecycle.py`, `delegation/execution.py`, `workflow_runs/` | Persist `allowed_models` snapshot on child delegation / workflow records at spawn. `run_subagent(model=X)` rejects disallowed `X`; omitted `model` or disallowed agent default redirects to `primary_model`. `continue_subagent` intersects persisted policy with current room policy. |
| 19 | **Listening & skill learning** | `listening/turn.py`, `skill_learning/runner.py`, `automations/runner.py` | Run under `room_model_policy_scope(policy)`. Disallowed `listen.model` / `skill_learning.model` / scheduled `model` targeting a locked room redirects to `primary_model` (or refuses explicit scheduled cloud model). Listening memory writes are blocked. |
| 20 | **Reactive triggers (`watch_room`, `watch_thread`)** | `triggers/` | Watching a locked room evaluates triage under that room's policy. When firing into `target_room_id`, propagate `intersect_policies(source_policy, target_policy)` into the dispatched turn (preventing cross-room exfiltration into an unlocked cloud room). |
| 21 | **Room topic generation** | `topic_generator.py` | If locked, use `primary_model` instead of hardcoded `"default"` (skip if `fail_closed`). |

---

## 5. Fail-Closed Outbound Enforcement Architecture

Relying solely on callers to remember the lock guarantees eventual regressions as new features are added. We combine **proactive resolution** (Section 4) with a **fail-closed outbound safety net**:

### 5.1 Active Policy Context (`src/mindroom/room_model_policy.py`)

```python
_ACTIVE_ROOM_MODEL_POLICY: ContextVar[RoomModelPolicy | None] = ContextVar(
    "active_room_model_policy",
    default=None,
)

@contextmanager
def room_model_policy_scope(policy: RoomModelPolicy | None) -> Iterator[None]:
    """Intersect ``policy`` with any already-active policy (can only narrow, never widen)."""
    current = _ACTIVE_ROOM_MODEL_POLICY.get()
    effective = intersect_policies(current, policy)
    token = _ACTIVE_ROOM_MODEL_POLICY.set(effective)
    try:
        yield
    finally:
        _ACTIVE_ROOM_MODEL_POLICY.reset(token)
```

- Because `room_model_policy_scope` **intersects** with any outer policy, nested work (subagents, team members, tool calls, triggers) can never accidentally widen a lock by entering a `None` scope.
- Async tasks spawned from a room turn (`asyncio.create_task`) inherit Python `ContextVar` values automatically; background queues (delegations, triggers, scheduled turns, Mem0 queue, thread summary tasks) explicitly capture `policy` at enqueue time and re-enter `room_model_policy_scope(policy)` on execution (intersected with the latest room policy).

### 5.2 Outbound Choke Points

Every outbound AI surface enforces `_ACTIVE_ROOM_MODEL_POLICY` before network I/O, raising `RoomModelPolicyViolation` (a dedicated exception that fallback/retry layers must **never** swallow into another provider):

1. **LLM Providers (`src/mindroom/providers/registry.py`)**:
   - `build_model_provider` checks `policy.allows_model(model_name)` before building and filters `fallback_chain`.
   - `_build_single_provider` wraps every provider with a lightweight request-time guard stage (`_policy_guard_stage`) that re-checks `_ACTIVE_ROOM_MODEL_POLICY` on every `stream()`/`complete()` call — so even a cached or pre-built `ModelProvider` cannot be invoked inside a stricter policy scope.
2. **Judgments (`src/mindroom/judgment/evaluator.py`)**:
   - `_probability_client` refuses construction/execution if an active policy exists (since `typesafe` and `openai_decisions` are fixed cloud endpoints).
   - `judge_with_llm` / `judge_choice_with_llm` automatically flow through `build_model_provider` (choke point #1).
3. **Embeddings (`src/mindroom/embeddings/factory.py` & `embeddings/base.py`)**:
   - Wrap non-local embedders (or check in `aembed` / `embed_texts` entry points) so any embedding call under an active policy with `not policy.embedder_allowed` raises `RoomModelPolicyViolation`.
4. **Reranker (`src/mindroom/knowledge/rerank.py`)**:
   - Check active policy before invoking any reranker unless `policy.reranker_allowed`.
5. **Speech & Calls (`src/mindroom/voice/handler.py`, `matrix_rtc/call_manager.py`, `custom_tools/matrix_voice_message.py`)**:
   - `transcribe_speech` checks `policy.stt_allowed`.
   - Realtime/Live call setup refuses when any active policy exists; Cascaded call setup checks both `stt.allow_in_locked_rooms` and `tts.allow_in_locked_rooms`.
   - `matrix_voice_message` checks its `allow_in_locked_rooms` override.

### 5.3 Room-State Refresh Before Dispatch

In `src/mindroom/room_settings.py`, `ALLOWED_MODELS` is added to `_SETTINGS` so every room's pre-dispatch `refresh_room_settings` keeps it fresh using the existing single-flight, numbered-order cache (zero extra round-trips on hot paths because `_REREAD_AFTER_SECONDS = 600.0` and live state events update `_known` immediately).

For background workers that do not receive live Matrix sync events (`memory/auto_flush.py`, `thread_export/workspace_sync.py`):
- `auto_flush` extracts `room_id` from `session_id` (existing helper) and resolves `ALLOWED_MODELS` via a Matrix room-state reader callback (matching how `_MemoryAutoFlushWorker` already checks `redacted_event_ids`), backed by `room_settings.py`'s shared cache. Confirmed unlocked rooms flush normally even immediately after a restart; confirmed locked rooms and transient read-error rooms are skipped rather than risking a leak.
- `thread_export/workspace_sync.py` reads the room's `io.mindroom.room_settings` (`allowed_models`) state alongside room membership during export planning (retracting exports only on a confirmed locked answer, and skipping without destroying exports on transient read errors — matching `thread_export/policy.py`'s existing retraction invariant).

---

## 6. Error Handling & User Experience

- **Locked room, disallowed `!model opus`**:
  `❌ Model 'opus' is not allowed in this room. Allowed models: local, local-fast.`
- **Locked room, disallowed `run_subagent(model="opus")`**:
  Returns clear tool error to the parent agent: `Model 'opus' is not allowed in this room (allowed: local, local-fast). Retry with an allowed model or omit model.`
- **Locked room, `fail_closed` (stale alias or empty YAML ∩ Matrix intersection)**:
  `🔒 This room's model lock cannot be satisfied (no configured models remain in allowed_models). No messages were sent to any model. Ask a room admin to update /room_model lock or server config.`
- **Locked room, `!room_model lock opus` when YAML ceiling is `[local]`**:
  `❌ Cannot allow 'opus': server configuration restricts this room to [local].`
- **Locked room, `memory(action="add", ...)`**:
  Tool returns clear non-fatal notice: `Memory writes are disabled in model-locked rooms to prevent private room content from being recalled in other rooms.`
- **Observability**: Emit structured logs (`room_model_policy_redirect`, `room_model_policy_skipped`, `room_model_policy_violation`) naming `room_id`, `subsystem`, `requested`, and `effective` (never message content).

---

## 7. Testing Strategy

1. **Zero-Request Canary Invariant Suite** (the core security test):
   - Spin up a local mock HTTP server recording every incoming request, and point a forbidden cloud LLM, cloud fallback, cloud `budgets.fallback_model`, cloud `typesafe`/`openai_decisions` judge, cloud OpenAI embedder, cloud Cohere reranker, and cloud OpenAI STT at it.
   - Lock a test room to `[local]` (pointing at a separate mock local server) and exercise: normal turn, local-model 500 error (triggering provider fallback + retry), over-budget user, thread auto-title, passive titling, text compaction, participation/mid-turn/cold-cache/router/contacts judgments, ad-hoc team formation, file-memory recall + `memory(action="add")`, knowledge search, voice message, subagent spawn + `run_subagent(model="cloud")`, reactive trigger triage + cross-room fire, `memory.auto_flush`, and `thread_export`.
   - **Assert:** forbidden cloud mock server receives **strictly 0 HTTP requests** across the entire suite.
2. **Policy & Fail-Closed Unit Tests (`tests/test_room_model_policy.py`)**:
   - YAML-only, Matrix-only, intersection ordering, empty intersection → fail-closed, stale Matrix alias (all stale → fail-closed; partial stale → valid subset), malformed state JSON → fail-closed, unconfirmed homeserver 5xx → fail-closed vs 404 → unlocked, `name@level` matching, `intersect_policies` monotonicity, `sentence_transformers` default `True` vs `openai`/`cohere` default `False`.
3. **Command & Catalog Tests**:
   - `!room_model lock`, `unlock`, `status`, admin-only enforcement, YAML ceiling enforcement, `!model` rejection, `io.mindroom.models.response` `room_policy` payload + `external_tool_agents` reporting.
4. **Cross-Room Isolation Tests**:
   - `auto_flush` skips locked-room sessions; `thread_export` excludes and retracts locked rooms; cross-room reactive trigger carries intersected policy into target room.
5. **Phase 2 (`mindroom-chat`)**:
   - Vitest unit tests for Room Settings › MindRoom lock tile, picker filtering, YAML-ceiling disabled options, warning banner, and Playwright e2e test locking a room and verifying picker filtering + state persistence.

---

## 8. Rollout & Phasing

1. **Phase 1 — Backend PR (`mindroom`)**:
   - Config schema (`room_allowed_models`, `allow_in_locked_rooms`), `room_model_policy.py`, `room_settings.py` (`ALLOWED_MODELS`), outbound choke points, subsystem integration, `!room_model lock/unlock`, `io.mindroom.models.response` `room_policy`, docs (`docs/configuration/models.md` & `docs/configuration/rooms.md`), and full canary test suite.
   - Backward-compatible: unlocked rooms have zero behavior change; existing Chat clients ignore the additive `room_policy` field until upgraded.
2. **Phase 2 — Client PR (`mindroom-chat`)**:
   - Privacy & Model Lock section in Room Settings › MindRoom, filtered model pickers, room lock badge, and screenshots/e2e verification.

---

## 9. Design Trade-offs Flagged for Review

1. **Top-level `room_allowed_models` vs `rooms.<key>.allowed_models`**: Top-level matches `room_models` and `room_thread_summary_models` and supports unmanaged `!room_id` rooms, at the cost of adding another `room_*` root key. Is top-level better, or should `rooms:` eventually unify unmanaged room policies?
2. **`allow_in_locked_rooms` naming vs `private` / `local`**: `allow_in_locked_rooms` is explicit about mechanism and avoids pretending MindRoom verifies network locality, though it is slightly verbose.
3. **Non-LLM judgment fallback (`typesafe` / `openai_decisions`)**: Redirecting `participation`/`mid_turn`/`contacts`/`triage` to an LLM judge on `primary_model` keeps features working automatically in locked rooms, vs abstaining/disabling which is stricter (avoids unexpected latency/quality differences on small local models).
4. **Memory reads inside locked rooms**: Allowing agents to *read* existing shared `MEMORY.md` / file memories while blocking *writes* lets an agent stay useful in a private room without leaking private-room facts outward — confirm whether one-way read (public → private) is the right default vs blocking reads too.
5. **Cold-start Matrix read failure (non-404)**: Failing closed when `refresh_room_settings` cannot reach the homeserver on first read prevents a transient outage from bypassing a Matrix-only lock, at the cost of blocking turns during homeserver state-read errors (note: if the homeserver is unreachable, replies can't be sent anyway).
