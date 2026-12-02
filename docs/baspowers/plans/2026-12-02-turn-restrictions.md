# Unified Turn Restrictions Policy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task with the skill named in **Execution**. Steps use checkbox (`- [ ]`) syntax.

**Execution:** baspowers:subagent-driven-development — cross-cutting refactor touching core runtime, tool middleware, Matrix relays, and durable SQLite stores; implemented by `sol@xhigh` with staged reviews (`sol` → `opus` + `astra`).

**Goal:** Replace MindRoom's ad-hoc `hook_source` watch-turn string checks and GitHub `watch_pr` prefix carve-out with a single monotonic `TurnRestrictions` value object and central `tool_hooks.py` enforcement gate, closing the 3 Matrix-relay bypasses and `watch_room(include_bots=True)` propagation gap.

**Architecture:** One dependency-free `TurnRestrictions(denied, github_pr_scope)` lattice in `src/mindroom/turn_restrictions.py` travels on `TurnOrigin`, `ToolRuntimeContext`, `DetachedRequesterContext`, Matrix wire (`com.mindroom.turn_restrictions`), and durable stores (`event_journal`, `tool_jobs`, `script_runs`, `workflow_runs`, `approval_continuations`). One enforcement gate in `tool_system/tool_hooks.py` (plus preflight before approval prompts) enforces `@tool(required_capability=...)` declarations across all execution surfaces.

**Tech Stack:** Python 3.12+, Pydantic v2, SQLite (migration-safe nullable JSON columns), pytest + pytest-asyncio, tach (`tach check --dependencies --interfaces`), ruff.

**Spec:** `docs/baspowers/specs/2026-12-02-turn-restrictions-design.md`

## Global Constraints

- Never store or infer security capabilities from `hook_source` string prefixes except inside `TurnRestrictions.from_legacy_hook_source(...)` (`LEGACY_COMPAT` migration reader).
- `ToolExecutionIdentity` and `TurnTrust` remain unchanged.
- No new `config.yaml` schema fields.
- Malformed non-`None` serialized `turn_restrictions` payloads must fail closed (`denied={AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}`, `github_pr_scope=None`), never widen to unrestricted.
- Preserve existing JSON error envelopes (`{"status": "error", "tool": ..., "message": ...}`) for `triggers`, `slack`, and `callback_manager` refusals.
- Keep `tach.toml` valid (`uv run --with tach tach check --dependencies --interfaces`).
- Soft size budget: target net **+50 to +150 prod LOC** over `origin/main` (deleting the old per-tool guards and `event_sources` watch helpers); keep tests focused on invariants and real execution seams (~1:1 test:prod).

## Review Focus

1. **Config reload widening & revocation during await:** A GitHub watch turn must fail `watch_pr` if `allowed_repos` changed (digest mismatch), subscriber was removed, or the source was shadowed/deleted during `_watch_pr`'s GitHub seeding await.
2. **Coalesced batch → router relay:** A coalesced batch mixing an unrestricted event and a restricted watch event (or two incompatible watch events) must forward the combined `TurnRestrictions` through `router/relay`, not just the primary event's raw wire field.
3. **All 4 outbound Matrix propagation paths + streaming edits:** `matrix_message(recipient=...)`, `matrix_message` without recipient observed by `watch_room(include_bots=True)`, normal/streaming/team replies (`delivery_gateway`, including `m.new_content`), and `matrix_api(send_event)` must all stamp derived `TURN_RESTRICTIONS_KEY` (and `matrix_api` must still recursively reject model-supplied `com.mindroom.*` keys).
4. **Late-job / replay monotonicity:** A `JOB_FOLLOW_UP` turn seeing a late or non-waking stricter job (e.g. Slack) must combine and persist the tightened `TurnRestrictions` inside the SQLite write transaction before collection/exposure, surviving restart/replay.
5. **Preflight before approval & script broker denial label:** Restricted calls that also match an approval rule must fail with policy refusal before emitting an approval card, and `script_runs/broker.py` must not mislabel `refused_by="turn_restrictions"` as `approval_denied`.
6. **Legacy upgrade recovery:** Pre-upgrade `ApprovalContinuation` (outer `stored["hook_source"]`), `ScriptRunRecord`, `WorkflowRun`, `tool_jobs` adapter (`watch_hook_source` / `source_turn.hook_source`), `JOB_FOLLOW_UP` journal source, and in-flight Matrix events with legacy watch `HOOK_SOURCE_KEY` must all decode conservatively without widening.

---

### Task 1: Core `TurnRestrictions` Lattice & Wire/Legacy Helpers

**Files:**
- Create: `src/mindroom/turn_restrictions.py`
- Modify: `src/mindroom/constants.py` (export `TURN_RESTRICTIONS_KEY`)
- Modify: `src/mindroom/matrix/large_messages.py` (add `TURN_RESTRICTIONS_KEY` to `_PASSTHROUGH_CONTENT_KEYS`)
- Modify: `tach.toml` (register `mindroom.turn_restrictions`)
- Test: `tests/test_turn_restrictions.py`

**Interfaces:**
- Produces: `AUTOMATION_WRITE_CAPABILITY`, `SLACK_WRITE_CAPABILITY`, `TURN_RESTRICTIONS_KEY`, `GitHubPRScope`, `TurnRestrictions`, `github_allowed_repos_digest(allowed_repos)`, `default_capability_denial_message(capability)`, `parse_turn_restrictions(raw)`, `from_legacy_hook_source(hook_source)`, `turn_restrictions_extra_content(restrictions, *, derived=False)`, `turn_restrictions_from_trusted_content(trusted_content)`.

- [ ] **Step 1:** Write `tests/test_turn_restrictions.py` testing lattice identity/union/scope-intersection (`combine`), `derived()`, `bind_thread_if_unbound()`, JSON round-trip, fail-closed malformed parsing, `from_legacy_hook_source` (Slack, legacy `slack-watch/`, GitHub, generic event_source, `github_pr:`, normal hooks), and `turn_restrictions_from_trusted_content` precedence.
- [ ] **Step 2:** Implement `src/mindroom/turn_restrictions.py`, export `TURN_RESTRICTIONS_KEY` in `constants.py`, add to `_PASSTHROUGH_CONTENT_KEYS` in `matrix/large_messages.py`, update `tach.toml`.
- [ ] **Step 3:** Run `tests/test_turn_restrictions.py` and `tach check`; commit.

---

### Task 2: Central Enforcement Gate (`tool_hooks.py`, `@tool`, Preflight, `script_runs/broker.py`)

**Files:**
- Modify: `src/mindroom/tool_system/authoring.py` (`ToolMark`, `@tool`)
- Modify: `src/mindroom/tool_system/tool_function.py` (`ToolFunction`, `ToolOutcome.refused_by`)
- Modify: `src/mindroom/tool_system/toolkits.py` (propagate metadata in `_adapt_function`)
- Modify: `src/mindroom/tool_system/runtime_context.py` (`ToolRuntimeContext.turn_restrictions`, `DetachedRequesterContext.turn_restrictions`, `DetachedToolRuntime.turn_restrictions`, `with_turn_restrictions`, delete `with_run_watch_provenance`)
- Modify: `src/mindroom/tool_system/tool_hooks.py` (`_ResolvedToolContext.turn_restrictions`, `check_turn_restrictions`, gate in `_execute_bridge` + live reload recheck)
- Modify: `src/mindroom/tool_system/agent_tool_calls.py` & `src/mindroom/agent_loop/tools.py` (preflight before approval pause)
- Modify: `src/mindroom/script_runs/broker.py` (preflight before script approval gate; distinguish `refused_by == "turn_restrictions"` from `approval_denied`)
- Test: `tests/test_turn_restrictions.py` (central gate via `run_tool_call` + `build_tool_hook_middleware`, detached fail-closed, approval preflight, live reload recheck, broker denial labeling)

**Interfaces:**
- Consumes: `TurnRestrictions`, `default_capability_denial_message` from Task 1.
- Produces: `@tool(required_capability=..., capability_verifier=..., capability_error_formatter=...)`, `check_turn_restrictions(...)`, `ToolRuntimeContext.turn_restrictions`, `ToolOutcome(refused_by="turn_restrictions")`.

- [ ] **Step 1:** Add gate & preflight tests in `tests/test_turn_restrictions.py`.
- [ ] **Step 2:** Wire `@tool` / `ToolFunction` / `toolkits.py` / `runtime_context.py` / `tool_hooks.py` / preflight / `script_runs/broker.py`.
- [ ] **Step 3:** Run `tests/test_turn_restrictions.py` and related tool-hook/broker tests; commit.

---

### Task 3: Declarative Tools, `EventSource`, & Trigger Dispatch

**Files:**
- Modify: `src/mindroom/event_sources.py` (add `EventSource.denied_capabilities`; remove `is_event_source_watch_turn`, `combine_watch_hook_sources`, `github_event_source_hook_source`, `github_event_source_id_from_hook_source`; keep `event_source_hook_source` / `github_pr_hook_source` / `LEGACY_SLACK_WATCH_HOOK_PREFIX` only where still needed for display/legacy reader)
- Modify: `src/mindroom/slack/event_source.py` (`SlackEventSource.denied_capabilities = frozenset({SLACK_WRITE_CAPABILITY})`; delete `started_by_slack_trigger`)
- Modify: `src/mindroom/reactive_triggers/models.py` (add `denied_capabilities: tuple[str, ...] = ()` on `TriggerEvent` captured at enqueue)
- Modify: `src/mindroom/reactive_triggers/external_sources.py` & `src/mindroom/reactive_triggers/service.py` (stamp enqueue-time `denied_capabilities`)
- Modify: `src/mindroom/reactive_triggers/dispatch.py` & `src/mindroom/reactive_triggers/matching.py` (stamp `TURN_RESTRICTIONS_KEY` on `ExternalEventSourceSpec`, `GitHubPRSourceSpec`, and `RoomMessageSourceSpec` when observing a trusted restricted managed message)
- Modify: `src/mindroom/custom_tools/triggers.py` (declare `required_capability`, `_verify_watch_pr_restriction` using bound `GitHubPRScope`, JSON error formatter, live commit recheck; delete `hook_source` checks)
- Modify: `src/mindroom/custom_tools/scheduler.py` (declare `required_capability` on `scheduler`, `schedule_tool_call`, `run_scheduled_call`; delete `hook_source` check)
- Modify: `src/mindroom/custom_tools/callback_manager.py` (declare `required_capability` + JSON formatter on `mint_callback`; delete `hook_source` check)
- Modify: `src/mindroom/custom_tools/slack.py` (declare `required_capability` + JSON formatter on `slack_send`, `slack_manage`; delete `started_by_slack_trigger` check)
- Modify: `src/mindroom/script_runs/policy.py` (remove stale `hook_source` comment on `_WORKFLOW_RESTRICTED_TOOLKITS`, keeping `"slack"` blocked for workflows and `script_check`)

**Interfaces:**
- Consumes: `TurnRestrictions`, `GitHubPRScope`, `github_allowed_repos_digest`, `@tool` capability fields from Tasks 1–2.
- Produces: Declarative capability enforcement across all 4 tools and `EventSource`s.

- [ ] **Step 1:** Update `event_sources.py`, `slack/event_source.py`, `reactive_triggers/*`, and the 4 custom tools.
- [ ] **Step 2:** Update unit tests in `tests/test_event_source_seam.py`, `tests/test_github_pr_watcher.py`, `tests/test_scheduler_tool.py`, `tests/test_callback_manager_tool.py`, `tests/slack/test_toolkit.py` to invoke tools through `run_tool_call` + `build_tool_hook_middleware` (and add reload-widening + mid-await revocation + `watch_room(include_bots=True)` tests).
- [ ] **Step 3:** Run targeted trigger/scheduler/callback/slack test suites; commit.

---

### Task 4: Ingress, `TurnOrigin`, Matrix Relays (3 Bypasses Closed), & Durable Stores

**Files:**
- Modify: `src/mindroom/turn_origin.py` (`TurnOrigin.restrictions`)
- Modify: `src/mindroom/turns/facts.py` (`IngressFacts.restrictions`, pass into `classify_turn_origin`)
- Modify: `src/mindroom/ingress_validation.py` (parse `TURN_RESTRICTIONS_KEY` with legacy fallback + bind `per_fire_root` / thread root once on `github_pr_scope`)
- Modify: `src/mindroom/coalescing/batch.py` (`TurnRestrictions.combine`)
- Modify: `src/mindroom/conversation_resolver.py` & `src/mindroom/turns/ingress.py` (thread `restrictions` through `MessageEnvelope.origin`)
- Modify: `src/mindroom/router/route_event.py` & `src/mindroom/router/relay.py` (forward validated batch/ingress `TurnRestrictions` via `TURN_RESTRICTIONS_KEY`, delete `is_event_source_watch_turn`)
- Modify: `src/mindroom/custom_tools/matrix_conversation_operations.py` (stamp derived `TURN_RESTRICTIONS_KEY` on outbound sends from restricted turns)
- Modify: `src/mindroom/delivery_gateway.py` (stamp derived `TURN_RESTRICTIONS_KEY` on replies, streaming edits / `m.new_content`, and team replies independently of `ACTING_REQUESTER_KEY`)
- Modify: `src/mindroom/custom_tools/matrix_api.py` (stamp derived `TURN_RESTRICTIONS_KEY` on `m.room.message` sends after `_validate_content`)
- Modify: `src/mindroom/delegation/lifecycle.py` (`turn_restrictions=context.turn_restrictions.derived()`)
- Modify: `src/mindroom/event_journal/approval_continuations.py` (serialize/deserialize `origin.restrictions` with legacy outer `stored["hook_source"]` fallback)
- Modify: `src/mindroom/tool_jobs/{runtime,conversation,follow_ups}.py`, `src/mindroom/event_journal/{journal,store}.py`, `src/mindroom/response_runner.py`, `src/mindroom/bot.py`, `src/mindroom/orchestration/tool_job_runtime.py`, `src/mindroom/custom_tools/workflow.py` (replace `WATCH_HOOK_SOURCE_KEY` / `hook_source` watch plumbing with `turn_restrictions`, transactional combine in `record_follow_up_turn_restrictions`, legacy fallback)
- Modify: `src/mindroom/script_runs/{models,legacy_schema,store,manager}.py`, `src/mindroom/orchestration/script_runtime.py` (`turn_restrictions_json` column + legacy `hook_source` read fallback)
- Modify: `src/mindroom/workflow_runs/{models,start,store,engine}.py`, `src/mindroom/_headless_workflow.py` (schema v4 `turn_restrictions_json` column + legacy `hook_source` read fallback + detached restore)
- Modify: `tach.toml`, `docs/external-triggers.md`, `docs/architecture/security-posture.md` (and bundled skill reference if needed)

- [ ] **Step 1:** Wire `TurnOrigin`, ingress, coalescing, router relay, and the 3 Matrix-relay bypass closures.
- [ ] **Step 2:** Wire `delegation`, `approval_continuations`, `tool_jobs`/`event_journal`/`response_runner`, `script_runs`, and `workflow_runs` with legacy migration readers.
- [ ] **Step 3:** Update & add tests covering: coalesced batch → router relay, all 3 Matrix-relay bypasses (including streaming `m.new_content` edit & `matrix_api` reserved-key rejection), late-job transactional tighten + restart replay, legacy `ApprovalContinuation`/`ScriptRunRecord`/`WorkflowRun`/`tool_jobs` upgrade decoding, and headless workflow / CLI catalog rebinding.
- [ ] **Step 4:** Run full relevant pytest suites remotely (`m2`/`m5`/`dev-lxc`), `ruff check` + `ruff format --check`, `mypy`, and `uv run --with tach tach check --dependencies --interfaces`; commit.
