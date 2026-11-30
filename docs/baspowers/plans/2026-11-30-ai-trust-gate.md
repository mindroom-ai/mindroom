# Tagged AI Destinations & Outbound Policy Gate Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task with the skill named in **Execution**. Steps use checkbox (`- [ ]`) syntax.

**Execution:** `baspowers:subagent-driven-development` — delegate each milestone task to a `sol@xhigh` (`minimal=True`) subagent with remote verification on `dev-lxc`/`m5`, followed by full parallel blind reviews (`opus` + `astra@xhigh`), simplification scan, and live throwaway verification.

**Goal:** Add explicit destination trust `tags`, an instance-wide positive-allowlist `ai_policy` (`default`, `purposes`, `tool_tags`), fail-closed enforcement across all 6 outbound AI choke points, and an offline `mindroom config ai-policy` audit CLI.

**Architecture:** One leaf schema module (`mindroom.config.ai_policy`) and one leaf policy gate module (`mindroom.ai_policy`) evaluate a pure set-intersection lattice (`allowed_tags(policy, purpose, scope_allowed=None)`). All 6 outbound AI boundaries (LLM pipeline, embeddings/Mem0, reranker, judgments, speech/calls, AI-service tools) enforce fail-closed before credential reads, SDK imports/installs, or HTTP calls, while `mindroom.ai_policy_audit` powers both the offline CLI and startup/`config validate` warnings.

**Tech Stack:** Python 3.13+, Pydantic v2, Typer + Rich, structlog, pytest / pytest-asyncio, tach.

**Spec:** `docs/baspowers/specs/2026-11-30-ai-trust-gate-design.md`

## Global Constraints

- **Explicit trust model:** Nothing is trusted by default (cloud or local); every destination starts with `tags: list[str] = []`.
- **Tag slug syntax:** `^[a-z0-9][a-z0-9._-]{0,63}$`, unique `list[str]`, lowercase only, rejecting `"any"` as a tag name.
- **9 purposes:** `chat`, `routing`, `judgment`, `summary`, `memory`, `embedding`, `rerank`, `speech`, `ai_tool` (`compaction` is merged into `chat`).
- **Policy on/off & validation:** `Config.ai_policy: AIPolicyConfig | None = None` (omitted = off). When present, `default` is required (`Literal["any"] | AITags`); reject `default: "any"` with empty `purposes: {}`. Config load never rejects valid mixed deployments with blocked destinations.
- **Exception contract:** `AIPolicyError(RuntimeError)` is intentionally NOT a `ProviderError` subclass (never retried, never fetches remote media, never cools down routes, never silently substitutes an outage fallback).
- **Module boundaries:** Keep `tach.toml` exact and cycle-free (`uv run --with tach tach check --dependencies --interfaces` and `tests/test_tach_visibility.py` must pass).
- **Secrets & sanitization:** Never echo API keys, URL userinfo, or query strings in errors, logs, or audit output.
- **Size target:** ~670–830 net prod LOC total, ~600–750 net test LOC (~1:1 ratio); reuse existing primitives and resolvers rather than duplicating logic.
- **Commit trailers:** End every agent commit with `Assisted-by: MindRoom GPT-6.2 Sol:openai/gpt-6.2-sol <https://github.com/mindroom-ai/mindroom>`.

## Review Focus

1. **Cached/reused handles across reloads or purposes:** Cached `ModelProvider`s, `_PolicyGatedEmbedder` (plus `embedder_client_signature` invalidation without re-embedding), `skill_learning/reviewer.py::_fork` reusing a `chat` provider for `memory`, and retained tool handles in `tool_hooks.py::_execute_bridge` must enforce policy at use time.
2. **Voice raw-audio bypass & notice deduplication:** When `voice.stt` is blocked by policy, `VoiceReadiness._normalize` must NOT fall through to `prepare_raw_voice_fallback_event` or `_text_only_fallback`; `VoiceIngress` must post one deduplicated notice without enqueuing an empty turn, and never cache a policy-blocked normalization result.
3. **Fallback chains & local-only helpers:** A blocked primary model must fail closed (`AIPolicyError`) without failing over; an allowed primary failing on outage/quota must skip disallowed fallbacks before `member.build()` and still succeed on a permitted fallback; `model_token_counter` must stay local-only and never fail on a blocked model.
4. **Silent credential-missing masking in tests:** Zero-request canary tests must seed fake credentials so missing-key early returns can never mask a broken policy gate, and assert transport call counters outside any `try/except` alongside a permitted control.
5. **Audit truthfulness & zero-secret guarantee:** `mindroom config ai-policy` must work with `ai_policy: None`, strip URL credentials/paths/queries when displaying hosts, warn on unused policy/destination tags, distinguish excluded fallbacks from blocked primaries, and list ungoverned egress (`mcp_servers`, non-AI network/code tools, plugins) without failing `--strict`.

---

### Task 1: Schema, Runtime Policy Gate & Choke Points 1–4 (Models, Embeddings/Mem0, Reranker, Judgments)

**Files:**
- Create: `src/mindroom/config/ai_policy.py`
- Create: `src/mindroom/ai_policy.py`
- Modify: `src/mindroom/config/{models.py,memory.py,judgment.py,knowledge.py,voice.py,calls.py,main.py,worker_projection.py}`
- Modify: `src/mindroom/providers/registry.py`, `src/mindroom/error_handling.py`, `src/mindroom/skill_learning/reviewer.py`
- Modify (1-line `purpose=`): `src/mindroom/routing.py`, `src/mindroom/teams/formation.py`, `src/mindroom/judgment/llm.py`, `src/mindroom/thread_summary/generation.py`, `src/mindroom/topic_generator.py`, `src/mindroom/call_transcripts/notes.py`, `src/mindroom/memory/auto_flush.py`, `src/mindroom/knowledge_graph/clients.py`, `src/mindroom/knowledge/chunk_context.py`, `src/mindroom/voice/handler.py`
- Modify: `src/mindroom/embeddings/factory.py`, `src/mindroom/embeddings/embedder_health.py`, `src/mindroom/memory/config.py`
- Modify: `src/mindroom/knowledge/{rerank.py,utils.py,retrieval.py}`, `src/mindroom/judgment/{rerank.py,evaluator.py,answers.py}`
- Modify: `tach.toml`
- Test: `tests/test_ai_policy.py`, `tests/test_ai_policy_enforcement.py`

**Interfaces:**
- Produces in `mindroom.config.ai_policy`:
  - `AIPurpose = Literal["chat", "routing", "judgment", "summary", "memory", "embedding", "rerank", "speech", "ai_tool"]`
  - `AI_PURPOSES: tuple[AIPurpose, ...]`
  - `AITags` (validated unique `list[str]`, slug regex `^[a-z0-9][a-z0-9._-]{0,63}$`, rejects `"any"`)
  - `AITagAllowlist = Literal["any"] | AITags`
  - `AIPolicyConfig(default: AITagAllowlist, purposes: dict[AIPurpose, AITagAllowlist] = {}, tool_tags: dict[str, AITags] = {})`
- Produces in `mindroom.ai_policy`:
  - `AIPolicyError(RuntimeError)` with attributes `purpose`, `destination`, `destination_tags`, `allowed_tags`, `hint`
  - `allowed_tags(policy: AIPolicyConfig | None, purpose: AIPurpose, *, scope_allowed: Collection[str] | None = None) -> frozenset[str] | None`
  - `check_tags_allowed(policy: AIPolicyConfig | None, *, purpose: AIPurpose, destination: str, tags: Collection[str], scope_allowed: Collection[str] | None = None) -> AIPolicyError | None`
  - `require_tags_allowed(...) -> None` (raises `AIPolicyError` and emits rate-limited `ai_policy_blocked` log)
  - `model_tags(models: Mapping[str, ModelConfig], model_name: str) -> tuple[str, ...]` (handles `name@level`)
  - `is_model_allowed(policy: AIPolicyConfig | None, models: Mapping[str, ModelConfig], model_name: str, *, purpose: AIPurpose) -> bool`
  - `require_model_allowed(policy: AIPolicyConfig | None, models: Mapping[str, ModelConfig], model_name: str, *, purpose: AIPurpose) -> None`
  - `log_ai_policy_blocked(*, site: str, purpose: AIPurpose, destination: str, error: AIPolicyError, consequence: str) -> None` (rate-limited per `(site, purpose, destination, policy_fingerprint)` so reload resets rate limit)

- [ ] **Step 1:** Implement `src/mindroom/config/ai_policy.py` and `src/mindroom/ai_policy.py`, add `tags: AITags = Field(default_factory=list)` to all 6 destination config models, add `ai_policy: AIPolicyConfig | None = Field(default=None)` to `Config`, and forward `ai_policy` in `config/worker_projection.py`.
- [ ] **Step 2:** Wire Choke Point 1 in `providers/registry.py` (`build_model_provider(..., purpose: AIPurpose = "chat")`, build-time check before `configured_model`/`_build_adapter`, stream-time `_policy_gate_stage` outside `wrap_provider` and `fallback_stream`, `allow_fallback` policy+budget composition, local-only `model_token_counter`), `error_handling.py` (`AIPolicyError` formatting), `skill_learning/reviewer.py::_fork` (`is_model_allowed(..., purpose="memory")`), and explicit `purpose=` args on the non-`chat` LLM callers.
- [ ] **Step 3:** Wire Choke Point 2 in `embeddings/factory.py` (gate before credential/SDK init + `_PolicyGatedEmbedder` + `embedder_client_signature` including tags & `embedding` allowlist), `embeddings/embedder_health.py` (unwrap `getattr(embedder, "inner", embedder)` in `_bound_probe_client_timeout` + re-probe on `embedding` policy change), and `memory/config.py` (gate both `memory.embedder` under `embedding` and `memory.llm` — or `()` when null — under `memory` before `ensure_optional_deps` / `AsyncMemory.from_config`).
- [ ] **Step 4:** Wire Choke Points 3 & 4 in `knowledge/rerank.py` + `knowledge/utils.py` + `knowledge/retrieval.py` + `judgment/rerank.py` (`build_reranker` fails closed before thread/SDK/ADC/batch; `retrieve()` catches `AIPolicyError` cleanly and preserves hybrid order) and `judgment/evaluator.py` + `judgment/answers.py` (add `"policy_blocked"` to `JudgmentFailure`; gate probability backends at bind & evaluate time; catch `AIPolicyError` from `LLMJudgmentConfig` → safe abstention).
- [ ] **Step 5:** Update `tach.toml` for `mindroom.config.ai_policy` and `mindroom.ai_policy` and all modified modules.
- [ ] **Step 6:** Write `tests/test_ai_policy.py` (schema validation, tag inheritance, all 5 policy workflows, replacement hints, `scope_allowed` intersection, `worker_projection`) and `tests/test_ai_policy_enforcement.py` (shared `forbid_outbound_network` zero-request canary fixture + Choke Points 1–4 coverage including permitted controls).
- [ ] **Step 7:** Verify remotely (`dev-lxc` or `m5`): run `pytest tests/test_ai_policy.py tests/test_ai_policy_enforcement.py tests/test_tach_visibility.py` (default addopts), targeted existing tests (`test_knowledge_rerank.py`, `test_embedder_health.py`, `test_judgment*.py`, `test_fallback*.py`), `ruff check`, `mypy`, and `tach check --dependencies --interfaces`. Commit Milestone 1.

---

### Task 2: Choke Points 5 & 6 (Speech, Voice Readiness/Ingress, Dictation, Calls & AI-Service Tools)

**Files:**
- Modify: `src/mindroom/voice/handler.py`, `src/mindroom/voice/readiness.py`, `src/mindroom/voice/ingress.py`, `src/mindroom/api/dictation.py`
- Modify: `src/mindroom/matrix_rtc/call_backends.py`, `src/mindroom/matrix_rtc/call_manager.py`
- Modify: `src/mindroom/tool_system/{declarations.py,registration.py,settings.py,agent_tools.py,metadata.py,tool_hooks.py}`
- Modify: `src/mindroom/avatar_generation.py`, `src/mindroom/cli/doctor.py`
- Modify: `tach.toml`
- Test: `tests/test_ai_policy_enforcement.py`

**Interfaces:**
- Consumes: `mindroom.ai_policy` (`AIPolicyError`, `check_tags_allowed`, `require_tags_allowed`, `log_ai_policy_blocked`)
- Produces:
  - `BUILTIN_AI_SERVICE_TOOLS: frozenset[str]` (the 20 built-in external AI/hybrid toolkits) and `ToolMetadata.ai_service_tool: bool = False` in `mindroom.tool_system.declarations` (omitted from `export_tools_metadata` in `tool_system/settings.py`)
  - `is_ai_service_tool(tool_name: str, metadata: ToolMetadata | None = None) -> bool` and `check_tool_allowed(policy, tool_name, metadata=None)` / `require_tool_allowed(...)` in `mindroom.ai_policy` (or taking `is_ai_service: bool` so `mindroom.ai_policy` remains a pure leaf without importing `tool_system`!)

- [ ] **Step 1:** Wire Choke Point 5 for STT & Voice:
  - Gate `resolve_stt_connection` and `transcribe_speech` in `voice/handler.py` under `purpose="speech"` before key lookup or `httpx.AsyncClient`.
  - Check `voice.stt` policy at the top of `prepare_voice_message` *before* `_voice_normalization_cache` lookup or audio download, raising `AIPolicyError` (never caching policy-blocked outcomes).
  - Update `VoiceReadiness._normalize` and `VoiceReadiness.prepare` (`voice/readiness.py`) to propagate `AIPolicyError` instead of falling through to `prepare_raw_voice_fallback_event` or `_text_only_fallback` or `IngressRetryError`.
  - Update `VoiceIngress` (`voice/ingress.py`) to catch `AIPolicyError` from readiness, skip enqueuing an empty turn, log `ai_policy_blocked`, and send one deduplicated user-visible notice (via `journal.claim_room_event` with key `"voice_policy_blocked"`, skipping rooms where `send_refused(room_id)` is true): `"Audio wasn't processed because voice.stt is blocked by AI policy (speech)."`
  - Update `api/dictation.py` so policy-blocked `voice.stt` returns a clear 403/policy refusal instead of silent `_DICTATION_OFF`.
- [ ] **Step 2:** Wire Choke Point 5 for MatrixRTC Calls:
  - Update `resolve_voice_backend` (`matrix_rtc/call_backends.py`) to accept `ai_policy: AIPolicyConfig | None = None` and check `RealtimeCallProfile.tags` / `LiveCallProfile.tags`, or both `CascadedCallProfile.{stt,tts}.tags`, under `purpose="speech"` before credential lookup (returning `None` + logging `ai_policy_blocked`).
  - Pass `ai_policy=self._config.ai_policy` from both `resolve_voice_backend` call sites in `matrix_rtc/call_manager.py`.
- [ ] **Step 3:** Wire Choke Point 6 for AI-Service Tools, Avatar CLI & Doctor:
  - Add `BUILTIN_AI_SERVICE_TOOLS: frozenset[str]` (the 20 toolkits from spec §4) and `ai_service_tool: bool = False` on `ToolMetadata` (`declarations.py`), plumb into `register_tool_with_metadata` (`registration.py`), and omit `ai_service_tool` from `export_tools_metadata` (`settings.py`).
  - Filter policy-blocked AI-service tools in `AgentTools` (`tool_system/agent_tools.py`: `tool_names`, `_available_authored`, `_visible_authored`) while keeping `facts.tool_names` unfiltered for audit.
  - Enforce in `get_tool_by_name` (`tool_system/metadata.py`) before `ensure_tool_deps` / class load, and in `tool_system/tool_hooks.py::_execute_bridge` on `registered_toolkit` + `resolved_context.config` (covers retained handles & workers).
  - Gate `avatar_generation.py` under `purpose="ai_tool"` (`tool_tags.get("avatar_generation", ())`) and skip policy-blocked inference probes in `cli/doctor.py`.
- [ ] **Step 4:** Update `tach.toml` for all modified modules.
- [ ] **Step 5:** Extend `tests/test_ai_policy_enforcement.py` with zero-request canary tests for Choke Points 5 & 6 (STT, dictation refusal, `VoiceReadiness`+`VoiceIngress` raw-audio suppression + deduplicated notice, `voice.intelligence` raw-transcript fallback, `resolve_voice_backend` realtime/live/cascaded, `AgentTools` filtering, `get_tool_by_name`, `tool_hooks._execute_bridge` retained-handle revoke-then-use, `avatar_generation`).
- [ ] **Step 6:** Verify remotely (`dev-lxc` or `m5`): run `tests/test_ai_policy*.py`, targeted voice/call/tool tests, `tests/test_tach_visibility.py`, `ruff check`, `mypy`, and `tach check --dependencies --interfaces`. Commit Milestone 2.

---

### Task 3: Offline Audit Engine, `mindroom config ai-policy` CLI & Startup/`config validate` Warnings

**Files:**
- Create: `src/mindroom/ai_policy_audit.py`
- Modify: `src/mindroom/cli/config.py`, `src/mindroom/orchestration/config_warnings.py`
- Modify: `tach.toml`
- Test: `tests/test_ai_policy.py`

**Interfaces:**
- Consumes: `mindroom.ai_policy`, `mindroom.config.*`, `mindroom.tool_system.agent_tools`, `mindroom.tool_system.declarations`, `mindroom.tool_system.registry`
- Produces in `mindroom.ai_policy_audit`:
  - `AIPolicyAuditReport`, `AIAuditEntry`, `AIFallbackAuditEntry`, `UngovernedEgressEntry` dataclasses + `to_dict()` JSON serializer
  - `audit_ai_policy(config: Config) -> AIPolicyAuditReport` (strictly offline, zero credential reads, zero network calls, sanitized `scheme://host[:port]` endpoints, both policy views, active sites reusing config resolvers, unused-tag warnings, ungoverned egress inventory)

- [ ] **Step 1:** Implement `src/mindroom/ai_policy_audit.py` covering every active AI call site listed in spec §5.2, sanitized endpoint formatting (strip userinfo/path/query), bidirectional policy summary (per-purpose accepted tags + per-tag granted purposes), unused-tag warnings (policy tags matching zero destinations + destination tags unused by policy), primary vs excluded-fallback distinction, and informational ungoverned egress inventory (`mcp_servers`, enabled non-AI network/code tools, configured plugins).
- [ ] **Step 2:** Add `mindroom config ai-policy` (`--path/-p`, `--json`, `--strict`, `--blocked-only`) to `src/mindroom/cli/config.py` (works with or without `ai_policy` configured; `--strict` exits `1` only on blocked primary active sites), and add non-blocking `ai_policy` blocked-site + unused-tag warnings to `mindroom config validate`.
- [ ] **Step 3:** Add `_warn_about_ai_policy(config)` to `src/mindroom/orchestration/config_warnings.py` (startup & reload warnings for blocked active sites and unused tags; excluded fallbacks logged at info, not warning).
- [ ] **Step 4:** Update `tach.toml` for `mindroom.ai_policy_audit`, `mindroom.cli.config`, and `mindroom.orchestration.config_warnings`.
- [ ] **Step 5:** Add comprehensive audit, CLI (`--json`, `--strict`, `--blocked-only`, policy-off mode, secret-free host sanitization, ungoverned egress), and `config validate` / startup warning tests to `tests/test_ai_policy.py`.
- [ ] **Step 6:** Run full verification remotely (`dev-lxc` or `m5`): `pytest` on all new & touched suites with default addopts, `tests/test_tach_visibility.py`, `ruff check`, `ruff format --check` on changed files, `mypy`, and `tach check --dependencies --interfaces`. Commit Milestone 3.
