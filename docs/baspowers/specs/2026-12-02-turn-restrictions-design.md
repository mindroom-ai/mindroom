# Unified Turn Restrictions Policy Design

**Date:** 2026-12-02
**Status:** Approved for implementation (cross-model reviewed by Gemini 4 Neon and Astra)
**Supersedes:** Ad-hoc `hook_source` string-prefix watch-turn guards from PR #4423 and PR #4690

## Problem

MindRoom currently tracks "this turn was triggered by untrusted external input" as ad-hoc `hook_source` string prefixes (`event_source:*`, `event_source:github:*`, `github_pr:*`, `slack-watch/*`). That approach has three structural flaws:

1. **Scattered per-tool string parsing:** `triggers.py`, `scheduler.py`, `callback_manager.py`, and `slack.py` each inspect `hook_source` independently, and `triggers.py` hardcodes a `event_source:github:<id>` carve-out.
2. **Brittle manual plumbing and live bypasses:** Every async boundary had to forward watch-specific `hook_source` strings by hand. Three Matrix-relay paths still bypass the guards today: `matrix_message(action="send", recipient=...)`, normal agent replies carrying `ACTING_REQUESTER_KEY`, and `matrix_api(action="send_event")`, plus `watch_room(include_bots=True)` observing restricted managed output.
3. **Conflation of concerns:** `hook_source` is needed for display/logging, Slack reply mirroring, hook re-entrancy, and episode classification. Overloading it as a security carrier also fails to bind scoped allowances (such as same-thread `watch_pr`) to the admitted requester, agent, room, thread, and source config.

## Design Goals

- **Single source of truth:** One small, immutable, monotonic `TurnRestrictions` value carried on `TurnOrigin` and `ToolRuntimeContext` (and `DetachedRequesterContext` for roomless runs), leaving `ToolExecutionIdentity` (worker/principal routing) and `TurnTrust` (Matrix metadata sender authenticity) untouched.
- **Single enforcement gate:** Central capability enforcement in `tool_hooks.py` (`_execute_bridge`) plus shared preflight before approval cards/jobs, driven by declarative metadata on `@tool` / `ToolFunction`.
- **Bound, reload-safe `GitHubPRScope`:** Replace the `event_source:github:*` string carve-out with one typed `GitHubPRScope` bound at delivery/ingress to `(source_id, requester_id, agent_name, room_id, thread_id, allowed_repos_digest)`, live-rechecked at execution and commit.
- **Zero new `config.yaml` knobs:** Safe defaults per source; `EventSource.denied_capabilities` lets built-in/plugin sources add extra denials (never widen).
- **Delete, don't layer:** Remove all per-tool `hook_source` watch checks, `started_by_slack_trigger`, `is_event_source_watch_turn`, `combine_watch_hook_sources`, `github_event_source_*`, and `ToolRuntimeContext.with_run_watch_provenance()`.

## Architecture

### 1. Data Model (`src/mindroom/turn_restrictions.py`)

Dependency-free module (no heavy imports, clean `tach.toml`):

- Capability constants:
  - `AUTOMATION_WRITE_CAPABILITY = "automation:write"`
  - `SLACK_WRITE_CAPABILITY = "slack:write"`
- Wire key:
  - `TURN_RESTRICTIONS_KEY = "com.mindroom.turn_restrictions"` (exported in `constants.py`, added to `matrix/large_messages.py:_PASSTHROUGH_CONTENT_KEYS`; already covered by `MINDROOM_RESERVED_PREFIXES` recursive rejection in `matrix_api.py`).
- Types:
  - `GitHubPRScope(source_id: str, requester_id: str, agent_name: str, room_id: str, thread_id: str | None, allowed_repos_digest: str)`:
    - `allowed_repos_digest`: SHA-256 hex digest of sorted lowercase `allowed_repos` at dispatch, so config reload can never widen an already-dispatched turn to newly added repositories (and live checks still enforce removals and subscriber checks).
    - `thread_id`: set at dispatch for existing threads, or `None` for a newly created per-fire thread root and bound once at trusted ingress to the event's `event_id` (or resolved thread root).
  - `TurnRestrictions(denied: frozenset[str] = frozenset(), github_pr_scope: GitHubPRScope | None = None)`:
    - `is_restricted -> bool`: `bool(self.denied)`.
    - `denies(capability: str) -> bool`: `capability in self.denied`.
    - `derived() -> TurnRestrictions`: keeps `denied`, clears `github_pr_scope = None`.
    - `bind_thread_if_unbound(thread_id: str | None) -> TurnRestrictions`: binds `github_pr_scope.thread_id` once at trusted ingress when `github_pr_scope` is set with `thread_id is None` and `thread_id` is non-empty.
    - `combine(policies: Iterable[TurnRestrictions | None]) -> TurnRestrictions`: monotonic meet-semilattice (matching `ai_policy.py`):
      - Unrestricted / `None` operands are identity elements.
      - `denied` is the union of all operands' `denied` sets.
      - `github_pr_scope` survives **only** when every operand that denies `AUTOMATION_WRITE_CAPABILITY` has an equal non-`None` `github_pr_scope`; otherwise `None`.
    - `to_dict() -> dict[str, object] | None`: returns `None` when unrestricted; omits `github_pr_scope` when `None`.
    - `parse_turn_restrictions(raw: object) -> TurnRestrictions`: `None` -> unrestricted; malformed non-`None` payloads **fail closed** to `TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}))` (with warning log, never granting a `github_pr_scope`).
    - `from_legacy_hook_source(hook_source: str | None) -> TurnRestrictions`: single `LEGACY_COMPAT` migration helper decoding pre-upgrade `event_source:*`, `event_source:github:*`, `github_pr:*`, `slack-watch/*`. Restores denials conservatively (`github_pr_scope=None` for legacy strings without bound scope).
    - `turn_restrictions_extra_content(restrictions: TurnRestrictions, *, derived: bool = False) -> dict[str, object]`.
    - `turn_restrictions_from_trusted_content(trusted_content: Mapping[str, object]) -> TurnRestrictions`: reads `TURN_RESTRICTIONS_KEY` if present, else falls back to `from_legacy_hook_source(trusted_content.get(HOOK_SOURCE_KEY))`. Never called on untrusted sender content.

### 2. Central Enforcement Gate & Tool Declarations

- **`ToolMark` (`authoring.py`), `@tool`, `ToolFunction` (`tool_function.py`), `toolkits.py`:**
  - `required_capability: str | Callable[[Mapping[str, Any]], str | None] | None = None`
  - `capability_verifier: Callable[[ToolRuntimeContext, Mapping[str, Any], TurnRestrictions], str | None] | None = None`
  - `capability_error_formatter: Callable[[str], str] | None = None` (preserves JSON error envelope for `triggers`, `slack`, `callback_manager`).
- **`ToolOutcome.refused_by`:** Extend to `Literal["plugin_hook", "approval", "turn_restrictions"] | None = None`.
  - In `invocation.py`, non-`plugin_hook` refusals continue mapping to `CallResult("denied", value)`.
  - In `script_runs/broker.py`, distinguish `refused_by == "turn_restrictions"` from `"approval"` so policy refusals are never mislabeled `approval_denied`.
- **Single decision helper `check_turn_restrictions(restrictions, *, function, arguments, runtime_context) -> str | None`:**
  1. Resolve `cap = function.required_capability(arguments)` if callable else `function.required_capability`.
  2. If `cap is None` or `not restrictions.denies(cap)`: return `None`.
  3. If `function.capability_verifier is not None` and `runtime_context is not None`: call verifier; return its error string (or `None` if allowed).
  4. Otherwise return the default denial message for `cap`.
- **Enforcement points:**
  1. **`tool_system/tool_hooks.py` (`_execute_bridge`):** Check immediately after `_require_live_ai_tool_policy` (before plugin before-hooks, approval gate, environment hooks, credentials, or body), and recheck inside `tool(**kwargs)` if `live is not admitted_config`. Declined calls return `ToolOutcome(content=formatted, is_error=True, refused_by="turn_restrictions")`.
  2. **Preflight before approval prompts:** Run `check_turn_restrictions` before pausing for approval cards in `plan_tool_batch` / CLI catalog admission / `script_runs/broker.py` so restricted turns cannot spam approval prompts for categorically forbidden actions.
  3. **Live commit recheck in `triggers._watch_pr`:** Re-verify `GitHubPRScope` + live config/registry + resolved target right before persisting to `ReactiveTriggerStore` (guards against config/registry changes during GitHub API seeding await).
- **Tool declarations (deleting all per-tool `hook_source` checks):**
  - `triggers.triggers_write`: `required_capability=AUTOMATION_WRITE_CAPABILITY`, `capability_verifier=_verify_watch_pr_restriction`, JSON formatter.
  - `scheduler.scheduler`: `required_capability=lambda args: None if args.get("action") == "list" else AUTOMATION_WRITE_CAPABILITY` (unknown/missing action stays guarded).
  - `scheduler.schedule_tool_call` & `run_scheduled_call`: `required_capability=AUTOMATION_WRITE_CAPABILITY`.
  - `callback_manager.mint_callback`: `required_capability=AUTOMATION_WRITE_CAPABILITY`, JSON formatter.
  - `slack.slack_send` & `slack.slack_manage`: `required_capability=SLACK_WRITE_CAPABILITY`, JSON formatter.

### 3. Event Sources & Dispatch

- `EventSource.denied_capabilities: frozenset[str] = frozenset()` in `event_sources.py`.
- `SlackEventSource.denied_capabilities = frozenset({SLACK_WRITE_CAPABILITY})`.
- Capture `denied_capabilities` at event enqueue on `TriggerEvent` (unioned with `AUTOMATION_WRITE_CAPABILITY`), then union with live `source.denied_capabilities` at dispatch so a plugin reload cannot loosen queued firings.
- `reactive_triggers/dispatch.py`:
  - `ExternalEventSourceSpec`: stamps `TURN_RESTRICTIONS_KEY` with unioned denials; attaches `GitHubPRScope` only when `source_origin == "yaml"`, `firing.event.verified_source_kind == "github"`, unregistered `GitHubEventSourceConfig` in live config, and subscriber allowed. Keeps `HOOK_SOURCE_KEY = event_source_hook_source(source_id)` purely for display/logging.
  - `GitHubPRSourceSpec`: stamps `TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY}))` (no `github_pr_scope`).
  - `RoomMessageSourceSpec` (`watch_room`): when matching a trusted managed sender whose Matrix content carries `TURN_RESTRICTIONS_KEY` (or legacy watch `HOOK_SOURCE_KEY`), propagate `restrictions.derived()` onto the firing. Ordinary human room messages remain unrestricted.

### 4. Boundary Propagation & Closing Matrix-Relay Bypasses

1. **Ingress & `TurnOrigin`:**
   - `IngressFacts.restrictions: TurnRestrictions = TurnRestrictions()` parsed via `turn_restrictions_from_trusted_content(trusted_content)` and thread-bound via `bind_thread_if_unbound(...)`.
   - `TurnOrigin.restrictions: TurnRestrictions = TurnRestrictions()`.
   - `coalescing/batch.py`: combines `event.facts.restrictions` via `TurnRestrictions.combine(...)`.
   - `ToolRuntimeContext.turn_restrictions` populated from `source_envelope.origin.restrictions`; `DetachedRequesterContext.turn_restrictions` / `DetachedToolRuntime` carry restrictions for detached/headless execution.
2. **Router handoff:**
   - `router/route_event.py`: adds `TURN_RESTRICTIONS_KEY` to `_ROUTE_CONTEXT_KEYS`; deletes `is_event_source_watch_turn`.
   - `router/relay.py`: strips untrusted `TURN_RESTRICTIONS_KEY`, stamps the validated aggregate `TurnRestrictions` (from `PreparedIngress` / batch facts, not only primary `event.source`) verbatim (preserving `github_pr_scope` for direct router handoff).
3. **Closing the 3 Matrix-relay bypasses (always stamped with `derived=True`, independently of `ACTING_REQUESTER_KEY`):**
   - `custom_tools/matrix_conversation_operations.py`: `_send_matrix_text` stamps derived `TURN_RESTRICTIONS_KEY` on outbound messages from restricted turns (both recipient and non-recipient sends, so `watch_room(include_bots=True)` also observes it).
   - `delivery_gateway.py`: stamps derived `TURN_RESTRICTIONS_KEY` on replies (including streaming final edits / `m.new_content` and team replies) when `origin.restrictions.is_restricted`.
   - `custom_tools/matrix_api.py`: keeps recursive rejection of reserved `com.mindroom.*` keys in `_validate_content`, then stamps derived `TURN_RESTRICTIONS_KEY` on `m.room.message` sends from restricted turns.
4. **In-process delegation & durable async stores:**
   - `delegation/lifecycle.py`: `child_tool_runtime_context` sets `turn_restrictions=context.turn_restrictions.derived()`.
   - `event_journal/approval_continuations.py`: persists `restrictions` in `_origin_to_dict` / `_origin_from_dict`; legacy fallback checks outer `stored.get("hook_source")` when `"restrictions"` is absent.
   - `tool_jobs` + `event_journal` (`JOB_FOLLOW_UP`) + `response_runner` + `bot` + `orchestration/tool_job_runtime` + `custom_tools/workflow`: replace `WATCH_HOOK_SOURCE_KEY` / `hook_source` watch plumbing with `turn_restrictions` (`TurnRestrictions.combine`). `record_follow_up_turn_restrictions` reads and combines inside the SQLite write transaction. Follow-ups read and persist restrictions from all contributing jobs before collection/exposure.
   - `script_runs` & `workflow_runs`: replace `hook_source` field with `turn_restrictions: TurnRestrictions` stored in nullable `turn_restrictions_json TEXT` column (legacy migration reads `hook_source` column as `.derived()`); delete `ToolRuntimeContext.with_run_watch_provenance()`. Keep `"slack"` in `_SCRIPT_CHECK_RESTRICTED_TOOLKITS` and `_WORKFLOW_RESTRICTED_TOOLKITS` (removing only the stale `hook_source` comment).

## Scope Boundaries

- **Unchanged:** `watch_thread`, `watch_script` firings, direct Ed25519 webhooks, `callback_manager` wake-ups, and ordinary human `watch_room` firings keep their current unrestricted behavior.
- **No new YAML config fields** in this PR.
- **`hook_source` retained strictly for non-security metadata:** prompt labels (`execution_preparation`), Slack reply mirroring, automation episode/history classification, call origin display, and plugin hook depth.
