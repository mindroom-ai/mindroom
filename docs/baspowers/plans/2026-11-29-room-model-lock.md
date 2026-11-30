# Room Model Lock & Privacy Fence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task with the skill named in **Execution**. Steps use checkbox (`- [ ]`) syntax.

**Execution:** `baspowers:subagent-driven-development` — 5 sequential tasks spanning config, outbound choke points, non-LLM services, cross-room isolation, and commands/canary verification, where each task produces a sharp interface consumed by the next and benefits from fresh `sol@xhigh` context per task.

**Goal:** Enforce a fail-closed, explicit-trust room model lock (`room_allowed_models` YAML ceiling + `io.mindroom.room_settings` `allowed_models` + `allow_in_locked_rooms` service opt-ins) across every LLM, judgment, embedder, reranker, speech/call, AI-service tool, and cross-room data exit in MindRoom.

**Architecture:** Introduce a single policy module (`src/mindroom/room_model_policy.py`) backed by a 3-state `ContextVar` (`UNSCOPED` | `UNLOCKED` | `RoomModelPolicy`) and live `origin_room_ids` resolution. Pair proactive resolution at call sites with fail-closed enforcement at outbound AI choke points (`providers/registry.py`, `judgment/evaluator.py`, `embeddings/`, `knowledge/rerank.py`, `voice/handler.py`, `matrix_rtc/`, `agent_tool_calls.py`) and cross-room isolation guards (memory writes, `auto_flush`, `thread_export`/`dreaming`, `skill_learning`, `knowledge_graph`, cross-room Matrix reads/sends, fork prefixes, reactive triggers).

**Tech Stack:** Python 3.12+, Pydantic v2, `contextvars`, `asyncio`, SQLite FTS5, `pytest`, `tach` architecture dependency checker.

**Spec:** `docs/baspowers/specs/2026-11-29-room-model-lock-design.md`

## Global Constraints

- **Nothing trusted by default:** `allow_in_locked_rooms: bool = False` everywhere (`memory.embedder`, `reranker`, probability `judgments`, `SpeechServiceConfig` for `voice.stt` & `calls.profiles.<p>.{stt,tts}`, `matrix_voice_message`), regardless of provider or host.
- **No silent unlock:** malformed non-empty `allowed_models` Matrix state, unconfirmed cold-start read failure (non-404), all-stale aliases, or empty YAML ∩ Matrix intersection MUST return a fail-closed `RoomModelPolicy` (`is_fail_closed == True`).
- **Judgments abstain when disallowed:** never auto-substitute a disallowed probability or cloud LLM judge with a local LLM; treat as unconfigured (deterministic fallback for router/participation/mid_turn; skip `cold_cache`; fail closed for `contacts` and trigger `triage`).
- **3-state ContextVar:** default is `UNSCOPED` (never `None` meaning unlocked); `room_model_policy_scope` is strictly monotonic (can only narrow, never widen); detached `Context()` tasks and cross-room handoffs carry `origin_room_ids` and resolve live.
- **No duplicated service booleans on `RoomModelPolicy`:** compute global service permissions live via helper functions taking `(config, policy)`.
- **Module boundaries:** every new internal import must pass `uv run --with tach tach check --dependencies --interfaces`.
- **Commit attribution:** end every commit with `Assisted-by: MindRoom <display name>:<model id> <https://github.com/mindroom-ai/mindroom>`.
- **Remote tests:** run pytest/ruff/tach on a free remote host (`m5`, `m2`, or `dev-lxc`) rather than heavily loading `pc`.

## Review Focus

1. **Live-event lock vs cold-start read failure:** `observe_room_settings_event` stores live Matrix state as `_UNCONFIRMED` on purpose; a live lock event MUST activate the lock immediately rather than being treated as an unread cold-start failure (pinned in Task 1 tests).
2. **Unlocking a locked room must not backfill private history:** `memory.auto_flush` and `knowledge_graph` scan stored runs, not just live events; advancing the watermark past confirmed-locked turns prevents later unlocking from flushing private history into shared memory (pinned in Task 4 tests).
3. **Detached `Context()` tasks dropping the lock:** `bot.py`, `response_lifecycle.py`, and `scheduling/runtime.py` spawn tasks with empty `Context()`; enabling strict `require_scoped_outbound_ai` in tests catches any forgotten re-entry (pinned in Task 2 & Task 5 canary tests).
4. **`matrix_voice_message` silent OpenRouter fallback:** when `allow_in_locked_rooms=True` is set on `matrix_voice_message` without an explicit base URL (or if `TTS_URL` disappears), it must refuse rather than silently routing to OpenRouter (pinned in Task 3 tests).
5. **Non-admin host redaction & fail-closed repair:** `io.mindroom.models.response` must not leak internal URLs (like `http://192.168.1.5:10301`) to non-admins, and `!room_model status` / `!room_model unlock` / `!room_model lock ...` must still work without inference when a room is fail-closed (pinned in Task 5 tests).

---

### Task 1: Config Schema, `RoomSetting` (`ALLOWED_MODELS`), and `room_model_policy.py` Core

**Soft size target:** ~350–450 prod LOC, ~350–450 test LOC (reuse `resolve_room_scoped_value`, `split_model_reference`, and existing `room_settings.py` single-flight cache).

**Files:**
- Modify: `src/mindroom/config/main.py` (add `room_allowed_models: dict[str, list[str]]` + validators)
- Modify: `src/mindroom/config/memory.py` (add `allow_in_locked_rooms: bool = False` on `_MemoryEmbedderConfig`)
- Modify: `src/mindroom/config/knowledge.py` (add `allow_in_locked_rooms: bool = False` on `KnowledgeRerankerConfig`)
- Modify: `src/mindroom/config/judgment.py` (add `allow_in_locked_rooms: bool = False` on `_ProbabilityBackendConfig`)
- Modify: `src/mindroom/config/voice.py` (add `allow_in_locked_rooms: bool = False` on `SpeechServiceConfig`)
- Modify: `src/mindroom/room_settings.py` (add `ALLOWED_MODELS`, `_Malformed` sentinel, optional legacy fields, `SettingRead.read_at_least_once` & `malformed`, state-accessor helper for `ALLOWED_MODELS`)
- Create: `src/mindroom/room_model_policy.py`
- Modify: `tach.toml`
- Test: `tests/test_room_model_policy.py`

**Interfaces:**
- Produces in `src/mindroom/room_model_policy.py`:
  - `class RoomModelPolicyViolation(RuntimeError)`
  - `class PolicyScopeState(Enum)`: `UNSCOPED`, `UNLOCKED`
  - `@dataclass(frozen=True, slots=True) class RoomModelPolicy`: `room_id: str`, `allowed_models: tuple[str, ...]`, `fail_closed_reason: str | None = None`, `.is_fail_closed -> bool`, `.allows_model(model_ref: str) -> bool`
  - `resolve_room_model_policy(config: Config, runtime_paths: RuntimePaths, room_id: str) -> RoomModelPolicy | None`
  - `intersect_policies(a: RoomModelPolicy | None, b: RoomModelPolicy | None) -> RoomModelPolicy | None`
  - `resolve_origin_rooms_policy(config: Config, runtime_paths: RuntimePaths, origin_room_ids: Sequence[str]) -> RoomModelPolicy | None`
  - `policy_is_subset_of(narrower: RoomModelPolicy | None, broader: RoomModelPolicy | None) -> bool` (returns `True` iff every model allowed by `narrower` is allowed by `broader`; `None` is only a subset of `None`)
  - `redirect_model_for_policy(config: Config, runtime_paths: RuntimePaths, room_id: str | None, policy: RoomModelPolicy) -> str` (raises `RoomModelPolicyViolation` if `policy.is_fail_closed`; prefers room's resolved default model if allowed, else `policy.allowed_models[0]`)
  - `current_room_model_policy() -> RoomModelPolicy | PolicyScopeState`
  - `active_lock_policy() -> RoomModelPolicy | None` (returns `RoomModelPolicy` if locked, `None` if unlocked/unscoped; raises `RoomModelPolicyViolation` if `UNSCOPED` and `require_scoped_outbound_ai` is active)
  - `room_model_policy_scope(policy: RoomModelPolicy | None) -> AbstractContextManager[None]` (monotonic narrowing)
  - `strict_outbound_ai_scope(enabled: bool = True) -> AbstractContextManager[None]` (test/canary toggle for `require_scoped_outbound_ai`)
  - `policy_allows_embedder(config: Config, policy: RoomModelPolicy | None) -> bool`
  - `policy_allows_reranker(config: Config, policy: RoomModelPolicy | None) -> bool`
  - `policy_allows_stt(config: Config, policy: RoomModelPolicy | None) -> bool`
  - `policy_allows_speech_service(service: SpeechServiceConfig, policy: RoomModelPolicy | None) -> bool`
  - `policy_allows_judgment(settings: JudgmentConfig, policy: RoomModelPolicy | None) -> bool`
  - `enforce_active_model_allowed(model_ref: str, *, subsystem: str) -> None`
- Produces in `src/mindroom/room_settings.py`:
  - `ALLOWED_MODELS: RoomSetting[tuple[str, ...]]` included in `_SETTINGS`
  - `class AllowedModelsState(NamedTuple)`: `values: tuple[str, ...] | None`, `malformed: bool`, `read_failed_unverified: bool`
  - `cached_allowed_models_state(runtime_paths: RuntimePaths, room_id: str) -> AllowedModelsState`
  - `refresh_allowed_models(client: nio.AsyncClient, runtime_paths: RuntimePaths, room_id: str, *, force: bool = False) -> AllowedModelsState`

- [ ] **Step 1: Write unit tests in `tests/test_room_model_policy.py`** covering:
  - Config validation: valid `room_allowed_models`, empty list rejected, duplicate aliases rejected, unknown alias rejected, `@level` rejected, conflicting room key + alias/ID rejected, `room_models[r]` / `room_thread_summary_models[r]` outside `room_allowed_models[r]` rejected.
  - Default `allow_in_locked_rooms == False` across `memory.embedder` (including `sentence_transformers`), `reranker` (`cohere`, `sentence_transformers`, `vertex_ai`, `typesafe`, `openai_decisions`), `judgments` (`typesafe`, `openai_decisions`), `voice.stt`, and `calls.profiles` cascaded `{stt, tts}`.
  - `RoomSetting` `ALLOWED_MODELS`: `{"value": ["local"]}` parsed, `{}` / 404 → `None`, malformed non-empty (`{"value": []}`, `{"value": "str"}`, `{"value": ["local@high"]}`) → `malformed=True` (fail-closed!), live `observe_room_settings_event` activates lock immediately (NOT treated as unread!), cold-start 5xx read failure → `read_failed_unverified=True` (fail-closed!).
  - `resolve_room_model_policy`: YAML-only, Matrix-only, intersection preserving order, empty intersection → fail-closed, all-stale Matrix aliases → fail-closed, partial stale → valid subset + warning, `name@level` allowed when base allowed.
  - `redirect_model_for_policy`: prefers room's resolved default if allowed, else `allowed_models[0]`, raises on fail-closed.
  - 3-state `ContextVar`: default `UNSCOPED`, `room_model_policy_scope(None)` sets `UNLOCKED` from `UNSCOPED` but preserves outer lock (monotonic), `strict_outbound_ai_scope(True)` raises `RoomModelPolicyViolation` on `UNSCOPED`.
  - `policy_is_subset_of` truth table.
- [ ] **Step 2: Implement config schema fields, `room_settings.py` updates, `src/mindroom/room_model_policy.py`, and `tach.toml` entries.**
- [ ] **Step 3: Run `pytest tests/test_room_model_policy.py` and `tach check --dependencies --interfaces` on remote host; verify PASS.**
- [ ] **Step 4: Commit Task 1 with `Assisted-by` trailer.**

---

### Task 2: Outbound LLM/Judgment Choke Points & Turn/Summary/Compaction/Team/Router Enforcement

**Soft size target:** ~350–500 prod LOC, ~350–450 test LOC.

**Files:**
- Modify: `src/mindroom/providers/registry.py` (`build_model_provider` + request-time `_policy_guard_stage` + `fallback_chain` filter + `allow_fallback` check)
- Modify: `src/mindroom/turn_model.py` (`resolve_turn_model`, `resolve_team_turn_models`, `resolve_inherited_model`: enforce room policy, redirect inherited/stale choices, fail-closed on disallowed `budgets.fallback_model`)
- Modify: `src/mindroom/config/judgment_resolution.py` & `src/mindroom/judgment/evaluator.py` (abstain on disallowed judgments; choke point in `_probability_client`; skip `cold_cache` when `cheap_model` disallowed)
- Modify: `src/mindroom/thread_summary/generation.py`, `src/mindroom/thread_summary/automatic.py` (enter room policy scope, redirect summary model, skip on fail-closed)
- Modify: `src/mindroom/history/policy.py`, `src/mindroom/history/compaction.py`, `src/mindroom/history/manual.py` (redirect `compaction.model`, drop disallowed `compaction.fallback_model`)
- Modify: `src/mindroom/teams/formation.py` (`select_ad_hoc_team_mode`: accept `room_id`, abstain on disallowed `router_judgment`, redirect `config.router.model`)
- Modify: `src/mindroom/routing.py`, `src/mindroom/topic_generator.py` (enter policy scope, redirect router/topic models, abstain on disallowed `router_judgment`)
- Modify: `src/mindroom/turns/dispatch.py`, `src/mindroom/response_runner.py`, `src/mindroom/bot.py`, `src/mindroom/response_lifecycle.py`, `src/mindroom/scheduling/runtime.py` (enter `room_model_policy_scope` on room turns/dispatches AND re-enter via `origin_room_ids` inside detached `Context()` tasks; fail-closed turn aborts with clear user notice while allowing `!room_model` commands)
- Modify: `tach.toml` as needed
- Test: `tests/test_room_model_lock_enforcement.py`

**Interfaces:**
- Consumes: Task 1's `room_model_policy.py` functions and `room_settings.ALLOWED_MODELS`.
- Produces:
  - `build_model_provider(...)` and `_build_single_provider(...)` enforce active `RoomModelPolicy` at both build time and every request (`_policy_guard_stage`), and filter `fallback_chain` against the active policy.
  - `resolve_turn_model` / `resolve_team_turn_models` respect room policy and raise `RoomModelPolicyViolation` on fail-closed or disallowed budget fallback.
  - `select_ad_hoc_team_mode(..., room_id: str | None = None)`.
  - Judgment resolution helpers (`router_judgment`, `participation_judgment`, `mid_turn_judgment`, `cold_cache`, `cold_cache_judgment`, `contacts_judgment`) respect active room policy and return `None` (abstain) when disallowed.

- [ ] **Step 1: Write failing tests in `tests/test_room_model_lock_enforcement.py`** covering:
  - Pre-built cached `ModelProvider` blocked at request time inside a stricter `room_model_policy_scope`.
  - `fallback_chain` filters out disallowed cloud fallback when allowed local model errors (500).
  - `budgets.fallback_model` outside `allowed_models` raises `RoomModelPolicyViolation` instead of swapping.
  - Disallowed `typesafe`/`openai_decisions` judgments abstain (router falls through to LLM router; participation/mid_turn use deterministic fallback; `cold_cache` skipped when `cheap_model` disallowed; `contacts` fails closed). Opted-in `allow_in_locked_rooms=True` probability judgment runs normally.
  - Thread summary & passive titling redirect to room redirect target (skip if fail-closed).
  - Compaction redirects `compaction.model` and drops disallowed `compaction.fallback_model`.
  - Ad-hoc team mode redirects `config.router.model` under lock.
  - Detached `Context()` tasks in `response_lifecycle` / `scheduling/runtime` re-enter room policy scope (verified with `strict_outbound_ai_scope(True)`).
- [ ] **Step 2: Implement choke points and call-site updates across listed files.**
- [ ] **Step 3: Run `pytest tests/test_room_model_lock_enforcement.py` and `tach check` on remote host; verify PASS.**
- [ ] **Step 4: Commit Task 2 with `Assisted-by` trailer.**

---

### Task 3: Non-LLM Services (Embedder, Keyword-Only Knowledge Search, Reranker, Voice/Calls) & AI-Service Tool Gating

**Soft size target:** ~350–450 prod LOC, ~300–400 test LOC.

**Files:**
- Modify: `src/mindroom/embeddings/factory.py` & `src/mindroom/embeddings/base.py` (enforce `policy_allows_embedder` before embedding calls)
- Modify: `src/mindroom/knowledge/vector_store.py` (add `KnowledgeCollection.search_keyword_only(query: str, *, limit: int)` using existing FTS5 index without embeddings)
- Modify: `src/mindroom/knowledge/index_reader.py` (`PublishedIndexReader.asearch` uses `search_keyword_only` when active policy disallows embedder)
- Modify: `src/mindroom/knowledge/rerank.py` & `src/mindroom/knowledge/retrieval.py` (skip/block reranker when active policy disallows reranker)
- Modify: `src/mindroom/voice/handler.py` (`transcribe_speech` choke point, raw audio fallback when STT disallowed, redirect `voice.intelligence.model`)
- Modify: `src/mindroom/api/dictation.py` (return HTTP 403 when target `room_id` is locked and STT disallowed)
- Modify: `src/mindroom/matrix_rtc/call_manager.py`, `src/mindroom/matrix_rtc/call_origin.py`, `src/mindroom/matrix_rtc/transcript.py`, `src/mindroom/call_transcripts/transcriber.py`, `src/mindroom/call_transcripts/notes.py` (refuse `realtime`/`live` in locked rooms; check `stt`+`tts` `allow_in_locked_rooms` on `cascaded`; check origin room on call briefs; disable `CallTranscript` workspace/memory writes in locked rooms; tear down active call when room becomes locked via live event; enforce `voice.stt` + redirect `notes_model` in `call_transcripts`)
- Modify: `src/mindroom/tool_system/declarations.py`, `src/mindroom/tool_system/registration.py`, `src/mindroom/tools/{openai,gemini,groq,eleven_labs,cartesia,claude_agent,fal,replicate,lumalabs,modelslabs}.py`, `src/mindroom/agent_tool_calls.py` (add `ai_service_tool: bool = False` on `ToolMetadata`; refuse `ai_service_tool=True` in locked rooms)
- Modify: `src/mindroom/custom_tools/matrix_voice_message.py` & `src/mindroom/tools/matrix_voice_message.py` (add `allow_in_locked_rooms: bool = False` config; require explicit non-OpenRouter endpoint when locked, refusing silent OpenRouter fallback)
- Modify: `tach.toml` as needed
- Test: `tests/test_room_model_lock_services.py`

**Interfaces:**
- Consumes: Task 1 policy helpers (`policy_allows_embedder`, `policy_allows_reranker`, `policy_allows_stt`, `policy_allows_speech_service`, `active_lock_policy`).
- Produces:
  - `KnowledgeCollection.search_keyword_only(query: str, *, limit: int) -> list[...]`
  - `ToolMetadata.ai_service_tool: bool = False`
  - `CallManager.on_room_model_lock_changed(room_id: str) -> None` (tears down disallowed active calls)

- [ ] **Step 1: Write failing tests in `tests/test_room_model_lock_services.py`** covering:
  - Embedder choke point blocks calls under lock unless `memory.embedder.allow_in_locked_rooms=True`.
  - `PublishedIndexReader.asearch` returns FTS5 keyword matches with 0 embedder calls when locked & embedder disallowed, and hybrid matches when opted in.
  - Reranker skipped when locked unless `reranker.allow_in_locked_rooms=True`.
  - Voice messages fall back to raw audio when STT disallowed; run STT + redirect `voice.intelligence.model` when STT opted in; dictation API returns 403 when locked & STT disallowed.
  - `realtime`/`live` calls refused in locked rooms; `cascaded` allowed iff both `stt` & `tts` have `allow_in_locked_rooms=True`; `CallOrigin` locked room checked for call briefs; `CallTranscript` writes disabled; live lock event tears down active disallowed call.
  - All 10 `ai_service_tool=True` tools refused in locked rooms; `matrix_voice_message` refused unless `allow_in_locked_rooms=True` AND explicit base URL (silent OpenRouter fallback refused!).
- [ ] **Step 2: Implement non-LLM service guards, keyword-only FTS search, call teardown, and AI-service tool gating.**
- [ ] **Step 3: Run `pytest tests/test_room_model_lock_services.py` and `tach check` on remote host; verify PASS.**
- [ ] **Step 4: Commit Task 3 with `Assisted-by` trailer.**

---

### Task 4: Cross-Room Isolation (Memory, Auto-Flush, Mem0, KG, Thread Exports/Dreaming, Skill Learning, Delegation/Workflows, Matrix Read/Send, Fork Prefixes, Reactive Triggers)

**Soft size target:** ~400–500 prod LOC, ~350–450 test LOC.

**Files:**
- Modify: `src/mindroom/memory/_file_backend.py`, `src/mindroom/memory/_mem0_backend.py`, `src/mindroom/memory/auto_flush.py`, `src/mindroom/custom_tools/memory.py`, `src/mindroom/orchestrator.py` (file memory keyword fallback; `memory` tool write refusal; Mem0 write skip + pre-client embedder gate; `auto_flush` room-state reader callback advancing watermark past confirmed-locked turns so unlocking never backfills, deferring on transient read errors)
- Modify: `src/mindroom/knowledge_graph/ingestion.py` (skip & advance past locked-room runs)
- Modify: `src/mindroom/thread_export/policy.py`, `src/mindroom/thread_export/workspace_sync.py`, `src/mindroom/automations/dreaming.py` (exclude/retract confirmed-locked rooms, skip without retracting on transient error; `dreaming` checks room lock before reading exports)
- Modify: `src/mindroom/skill_learning/runner.py` (skip review for locked-room sessions)
- Modify: `src/mindroom/listening/` (run under locked room policy, block memory writes)
- Modify: `src/mindroom/delegation/lifecycle.py`, `src/mindroom/delegation/execution.py`, `src/mindroom/workflow_runs/` (carry `origin_room_ids` resolved live via `resolve_origin_rooms_policy`, reject disallowed explicit `run_subagent(model=...)`)
- Modify: `src/mindroom/custom_tools/matrix_message.py`, `src/mindroom/custom_tools/matrix_conversation_operations.py`, `src/mindroom/custom_tools/matrix_room.py`, `src/mindroom/custom_tools/matrix_api.py`, `src/mindroom/tool_system/attachment_helpers.py` (inbound read guard: `policy_is_subset_of(current, target_room_policy)`; outbound send guard: `policy_is_subset_of(target_room_policy, current)`)
- Modify: `src/mindroom/conversation_resolver.py` (`_with_fork_prefix` omits parent history from stricter locked rooms)
- Modify: `src/mindroom/reactive_triggers/service.py`, `src/mindroom/reactive_triggers/triage.py`, `src/mindroom/reactive_triggers/dispatch.py` (triage under source room policy; block cross-room delivery from locked source unless `policy_is_subset_of(target_policy, source_policy)`)
- Modify: `tach.toml` as needed
- Test: `tests/test_room_model_lock_isolation.py`

**Interfaces:**
- Consumes: Task 1 (`resolve_origin_rooms_policy`, `policy_is_subset_of`, `room_model_policy_scope`, `refresh_allowed_models`) and Task 2–3 choke points.
- Produces:
  - Cross-room authorization helpers in `src/mindroom/room_model_policy.py` (or `attachment_helpers.py`): `may_read_room_under_policy(...)`, `may_send_to_room_under_policy(...)`.

- [ ] **Step 1: Write failing tests in `tests/test_room_model_lock_isolation.py`** covering:
  - `memory` tool refuses `add`/`update`/`delete` inside locked room; reads degrade to keyword search when embedder disallowed.
  - `auto_flush`: advances watermark past confirmed-locked turns (so unlocking later does NOT backfill them!), defers on transient read error, flushes confirmed-unlocked rooms normally.
  - `mem0`: skips writes and blocks Mem0 client reads unless embedder opted in.
  - `knowledge_graph`: skips locked rooms.
  - `thread_export`: excludes & retracts confirmed-locked rooms, preserves exports on transient error; `dreaming` ignores exports of locked rooms even before retraction completes.
  - `skill_learning`: skips locked-room sessions.
  - Cross-room `matrix_message(read)` / `matrix_room` / `matrix_api_read`: cloud room refused reading locked room; locked room allowed reading unlocked room; equal-or-narrower locked room allowed reading broader locked room.
  - Cross-room `matrix_message(send)`: locked room refused sending to unlocked/broader room; allowed sending to equal-or-stricter locked room.
  - `_with_fork_prefix` omits locked parent room history in unlocked child room.
  - `reactive_triggers`: triage abstains/fails closed on disallowed judge; cross-room dispatch from locked source into unlocked target blocked.
  - `run_subagent`: rejects disallowed explicit `model=...`; inherits `origin_room_ids` resolved live on `continue_subagent`.
- [ ] **Step 2: Implement cross-room isolation across listed files.**
- [ ] **Step 3: Run `pytest tests/test_room_model_lock_isolation.py` and `tach check` on remote host; verify PASS.**
- [ ] **Step 4: Commit Task 4 with `Assisted-by` trailer.**

---

### Task 5: Commands (`!room_model lock/unlock/status`), Catalog (`room_policy`), Docs, and Zero-Request Canary Suite

**Soft size target:** ~250–350 prod LOC, ~350–450 test LOC.

**Files:**
- Modify: `src/mindroom/commands/room_model_commands.py` (`!room_model lock`, `!room_model lock <m1> [m2...]`, `!room_model unlock`, `!room_model status`; admin-only writes; YAML ceiling check; works in fail-closed rooms; external-tools caveat in chat)
- Modify: `src/mindroom/commands/model_commands.py` (reject `!model` / structured model selection outside `allowed_models`)
- Modify: `src/mindroom/model_catalog_receiver.py` (add capability `"room_model_lock"` and additive `room_policy` object; omit internal URLs for non-admins; define & emit `external_tool_agents`)
- Modify: `docs/configuration/models.md`, `docs/configuration/rooms.md`
- Test: `tests/test_room_model_lock_commands_and_catalog.py`
- Test: `tests/test_room_model_lock_canary.py` (the end-to-end **Zero-Request Canary Invariant Suite**)

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces:
  - `!room_model lock [model...]` / `!room_model unlock` / `!room_model status` command surface.
  - `io.mindroom.models.response` additive `room_policy` schema & `"room_model_lock"` capability (contract for Phase 2 `mindroom-chat` UI).

- [ ] **Step 1: Write failing tests in `tests/test_room_model_lock_commands_and_catalog.py` and `tests/test_room_model_lock_canary.py`**:
  - Commands: `!room_model lock` (0-arg locks to current room model), `!room_model lock local local-fast`, `!room_model unlock` (reports YAML ceiling if active), `!room_model status`, admin-only write enforcement, YAML ceiling rejection, fail-closed room still allows `status`/`unlock`/`lock`, chat warning when room agent has external tools, `!model opus` rejected in locked room.
  - Catalog: `io.mindroom.models.response` carries `"room_model_lock"` capability, accurate `room_policy` (YAML ∩ Matrix), `external_tool_agents`, and zero internal host URLs exposed in `services` to non-admins.
  - **Zero-Request Canary Suite**: local mock HTTP server A (forbidden cloud LLM, fallback, budget fallback, `typesafe`/`openai_decisions` judge, embedder, reranker, STT, OpenRouter TTS) vs local mock HTTP server B (allowed model). Enable `strict_outbound_ai_scope(True)`. Run full suite of paths (including 500 error triggering fallback, over-budget user, titles, compaction, judgments, team mode, memory read/write, knowledge FTS search, voice message, subagent, reactive trigger, `auto_flush`, `thread_export`, `dreaming`, `skill_learning`, cross-room read/send, AI-service tool). Assert: **0 HTTP requests to server A**, **≥ 1 successful HTTP request to server B**, **0 forbidden workspace writes**, **0 forbidden cross-room Matrix messages**, **0 `UNSCOPED` violations**.
- [ ] **Step 2: Implement command updates, catalog `room_policy`, and docs.**
- [ ] **Step 3: Run all new tests + existing model/room_settings/judgment/memory/knowledge/voice/trigger test suites + `ruff check` + `ruff format --check` + `tach check` on remote host; verify PASS.**
- [ ] **Step 4: Commit Task 5 with `Assisted-by` trailer.**
