# Subagent-to-Parent Channel and Inherited-Thread Safeguard

## Problem & Evidence

Subagents started via `run_subagent` / `continue_subagent` (in both standard and `minimal=True` modes) currently have only one way to talk to their caller: their final text reply when the turn ends. Meanwhile:

1. Neither standard nor minimal prompts tell a subagent that it is running as a subagent answering a parent agent (standard mode tells it *"a MindRoom agent in a Matrix chatroom"*; minimal mode says only *"You are … in minimal mode"*).
2. Subagents inherit the caller's live Matrix `(room_id, thread_id)` and `matrix_message` tool, whose description says *"`send` and `read` use the current conversation."*
3. Background subagents that register local files with `attachment(action="register", path=...)` cannot reliably hand `att_*` IDs to their parent across turns because `child_tool_runtime_context` shallow-copies the mutable `runtime_attachment_ids` list and later parent follow-up turns start with `attachment_ids=()`.

An empirical audit of DevAgent delegation logs found **20 unprompted `matrix_message(action="send")` calls** posted directly into the user's live Matrix thread. **100% of them were subagents trying to communicate with their parent**:
- **15 / 20**: handing back diffs, review reports, or screenshots via `attachments=[...]`.
- **5 / 20**: sending mid-run status updates or blocker heads-ups while a long run kept executing (e.g. unreachable host, dead SSH agent, early test failure, diffstat while remote pytest ran).
- **0 / 20**: messaging an unrelated Matrix room.

## Goals & Non-Goals

### Goals
1. Give every non-workflow subagent a dedicated, one-way child→parent channel (`subagent.notify_parent`) for mid-run updates, blockers, and registered `att_*` artifact handoffs without posting to Matrix.
2. Deliver `kind="blocker"` updates to the parent **mid-run** across all parent states (foreground-waiting, active running other tools, and idle with child in background) while letting the child keep working.
3. Deliver `kind="update"` notes quietly (at the parent's next tool-batch boundary if active, in `job(action="list"|"wait")`, or on completion) without waking an idle parent or breaking a blocking `run_subagent` wait.
4. Fix cross-turn `att_*` handoff isolation and authorization so a parent can inspect (`attachment(action="get", view=True)`), copy, or forward a subagent's registered files in the same turn or a later follow-up turn without bloating context with raw media bytes.
5. Give subagents clear subagent identity in both standard and minimal prompts (including authored personas), and add a single conversation-ownership guard in `MatrixMessageTools` preventing subagents from accidentally posting `action="send"` into the inherited caller Matrix conversation.

### Non-Goals
- No arbitrary multi-tool Matrix-write denylist (`react`, `chat_ui`, `thread_summary`, etc. stay untouched).
- No new top-level tool on the parent agent (zero added top-level tool schema tokens; parents reuse `run_subagent`, `job`, and `attachment`).
- No bidirectional subagent mailbox (subagents already use turn completion + `continue_subagent`; workflow nodes already use `workflow_peers`).
- No SQLite schema migrations or `DelegationChild` `LEGACY_COMPAT` changes (persisted state lives in `job.adapter["parent_channel"]`).
- No change to `delegation_depth == 0` top-level behavior or depth-0 `minimal_system_message` tokens.

## Global Constraints
- `notify_parent` is a child-only runtime-bound toolkit named `"subagent"` offering one function `notify_parent(message: str = "", attachment_ids: list[str] | None = None, kind: Literal["update", "blocker"] = "update") -> str`.
- `notify_parent` accepts `attachment_ids` only (registered via `attachment(action="register", path=...)`), never raw workspace paths, so it cannot bypass persona file-access or tool restrictions.
- `SubagentParentTools.build` is mutually exclusive with `WorkflowPeerTools.build`: workflow nodes (`child.workflow_run_id is not None`) keep `workflow_peers` and do not receive `subagent`.
- Nested subagents (`obs.parent is not None`, `depth >= 2`) must never read or mutate an outer depth-1 `current_job_id()`; updates stay strictly scoped to the immediate child observation `obs` and return to `obs.parent`.
- `SubagentParentTools` always runs inline/natively (`wait_mode -> "native"`, `approval_can_run_as_job -> False`), never behind approval rules, and authorizes in `ToolJobService` via `matches_caller(owner)` (mirroring `WorkflowPeerTools`).
- `child_tool_runtime_context` isolates `runtime_attachment_ids=list(context.runtime_attachment_ids)` so child registrations only become available to the parent when explicitly handed off via `notify_parent` and re-validated against retained storage and conversation scope.
- Idle-parent blocker wakes reuse `EventKind.JOB_FOLLOW_UP`, respect `_FOLLOW_UP_LIMIT`, and cap wakes per child turn (`MAX_BLOCKER_WAKES_PER_TURN = 3`) with a cooldown (`BLOCKER_WAKE_COOLDOWN_SECONDS = 30.0`) so a chatty subagent cannot spam turns.
- All `notify_parent` messages are redacted with `redact_sensitive_text`, capped at `MAX_PARENT_UPDATE_CHARS = 4_000`, `MAX_ATTACHMENTS_PER_NOTIFY = 5`, and `MAX_RETAINED_UPDATES = 10` (pruning routine updates before unread blockers).
- `MatrixMessageTools` refuses `action="send"` when `running_child_run() is not None` and the resolved destination matches the inherited caller conversation (`room_id == context.room_id`, `not new_thread`, `effective_thread_id == context.resolved_thread_id`), before rate limiting, attachment upload, or delivery.
- Privacy boundary: `notify_parent` never posts to Matrix, uploads media to Matrix, or adds report text to room job state; existing diagnostic tool traces/audit logs remain unchanged.

## Architecture & Component Design

### 1. Leaf State & Formatting Module: `src/mindroom/delegation/parent_updates.py`
Pure dataclasses and serialization helpers (acyclic Tach leaf; depends only on `mindroom.attachments.storage`, `mindroom.redaction`, `mindroom.tool_system.runtime_context`):
- `ParentUpdate(seq: int, kind: Literal["update", "blocker"], message: str, attachment_ids: tuple[str, ...], created_at: str)`
- `ParentChannelState(next_seq: int = 1, updates: tuple[ParentUpdate, ...] = (), delivered_seq: int = 0, woke_seq: int = 0, blocker_wakes: int = 0, last_blocker_wake_at: float | None = None, attachment_ids: tuple[str, ...] = ())`
- `PARENT_CHANNEL_KEY = "parent_channel"` (stored in `job.adapter[PARENT_CHANNEL_KEY]`).
- Functions:
  - `record_parent_update(state: ParentChannelState, *, message: str, attachment_ids: Sequence[str], kind: Literal["update", "blocker"], created_at: str) -> tuple[ParentChannelState, ParentUpdate]`
  - `undelivered_updates(state: ParentChannelState) -> tuple[ParentUpdate, ...]`
  - `latest_blocker_seq(state: ParentChannelState) -> int`
  - `has_unseen_blocker(state: ParentChannelState, *, after_seq: int = 0) -> bool`
  - `can_wake_for_blocker(state: ParentChannelState, *, now: float) -> bool`
  - `mark_delivered(state: ParentChannelState, up_to_seq: int) -> ParentChannelState`
  - `mark_blocker_woke(state: ParentChannelState, up_to_seq: int, *, now: float) -> ParentChannelState`
  - `parse_parent_channel(raw: object) -> ParentChannelState` / `serialize_parent_channel(state: ParentChannelState) -> dict[str, Any]`
  - `format_parent_updates(updates: Sequence[ParentUpdate], *, storage_path: Path | None, room_id: str | None, thread_id: str | None, heading: str | None = None) -> str`
  - `format_artifact_manifest(attachment_ids: Sequence[str], *, storage_path: Path | None, room_id: str | None, thread_id: str | None) -> str`
  - `grant_parent_attachments(context: ToolRuntimeContext | None, attachment_ids: Sequence[str]) -> tuple[str, ...]` — loads each retained `AttachmentRecord` from `context.storage_path`, verifies `record.room_id == context.room_id` and `record.thread_id == context.resolved_thread_id`, calls `append_tool_runtime_attachment_id(context, record.attachment_id)`, and returns the granted IDs.

### 2. Child Runtime Toolkit: `src/mindroom/custom_tools/subagent_parent.py`
Mirrors `WorkflowPeerTools`:
- `SubagentParentTools(Toolkit)` with `name="subagent"`, `tools=[self.notify_parent]`.
- `build(cls, *, enabled: bool) -> SubagentParentTools | None`: returns an instance when `enabled`, `(obs := running_child_run()) is not None`, and `obs.child.workflow_run_id is None`.
- `matches_caller(self, owner: ToolExecutionIdentity) -> bool`: checks `running_child_run()` matches `self._delegation_id` and `child_execution_identity(obs.child) == owner`.
- `notify_parent(self, message: str = "", attachment_ids: list[str] | None = None, kind: Literal["update", "blocker"] = "update") -> str`:
  1. Verifies live `obs` matches `self._delegation_id` and `self._owner`.
  2. Validates `kind in ("update", "blocker")`, non-empty `message.strip()` or `attachment_ids`, and `len(normalized_ids) <= 5`.
  3. Validates each `att_*` ID: must be available in the child's `ToolRuntimeContext`, must exist in retained storage (`load_attachment`), and must match the child's `(room_id, resolved_thread_id)` scope. Rejects non-retained/turn-only handles with a clear error.
  4. Records the update in `obs.parent_channel`.
  5. Checks whether this child owns the enclosing managed delegation job (`obs.parent is None` and `current_job_id()` resolves to an active `kind="delegation"` job whose `adapter["child"]["delegation_id"] == obs.child.delegation_id`).
     - If **managed depth-1 job**: calls `await runtime.record_parent_update(job_id, message=..., attachment_ids=..., kind=...)`, which atomically updates `job.adapter[PARENT_CHANNEL_KEY]`, persists via `_publish`, sets `entry.changed` (waking any foreground waiter on `kind="blocker"`), and sets `runtime.changed` (triggering `_admit_follow_ups` on `kind="blocker"`).
     - Otherwise (nested child `obs.parent is not None`, or inline/non-job execution): updates `obs.parent_channel` only.
  6. Returns honest JSON receipt: `{"status": "recorded", "seq": update.seq, "kind": update.kind, "attachment_ids": list(update.attachment_ids), "delivery": ...}`.

### 3. Wiring, Authority, and Cross-Turn Handoff
- `agents.py`: attach `SubagentParentTools.build(enabled=not disable_runtime_capabilities and not sandboxed)` right alongside `WorkflowPeerTools.build(...)`.
- `tool_jobs/execution.py`: add `SubagentParentTools` alongside `JobTools | WorkflowPeerTools` in `approval_can_run_as_job` and `wait_mode`.
- `orchestration/tool_job_runtime.py`: authorize `isinstance(tool.toolkit, SubagentParentTools)` via `matches_caller(owner)` right next to `WorkflowPeerTools`.
- `delegation/lifecycle.py`:
  - Add `parent_channel: ParentChannelState = field(default_factory=ParentChannelState)` to `ChildRunObservation`.
  - In `child_tool_runtime_context`: pass `runtime_attachment_ids=list(context.runtime_attachment_ids)` to isolate child mutations.
- `delegation/direct.py` & `delegation/execution.py`:
  - On inline/direct return, authorize `obs.parent_channel.attachment_ids` into the caller's `ToolRuntimeContext` via `grant_parent_attachments`, and append any undelivered updates + artifact manifest to the returned result text.
- `delegation/continuation.py`: preserve `job.adapter.get(PARENT_CHANNEL_KEY)` when building the continuation job adapter after restart.

### 4. Delivery Across All Parent States
- **Foreground blocking wait (`tool_jobs/runtime.py`):**
  - `ToolJobRuntime.wait` records `start_blocker_seq = latest_blocker_seq(parse_parent_channel(entry.job.adapter.get(PARENT_CHANNEL_KEY)))` for delegation jobs.
  - Inside the wait loop, if `entry.job.status not in TERMINAL_STATUSES` and `has_unseen_blocker(state, after_seq=max(state.delivered_seq, start_blocker_seq))`, marks updates up to `latest_blocker_seq(state)` delivered (persisting via `_publish` without consuming the job!) and returns `_JobWait(await self._snapshot(entry))`.
  - `format_job_handle(job)` includes any latest blocker/update text and `attachment_ids` when present; `job_summary(job)` includes `parent_updates` / `attachment_ids` for `job(action="list"|"wait")`.
  - Wait callers (`tool_jobs/execution.py` and `custom_tools/job.py`) call `grant_parent_attachments(context, state.attachment_ids)` when receiving a running handle or terminal outcome of a delegation job.
- **Active parent (`tool_jobs/notices.py`):**
  - Add `noticed_updates: dict[str, int]` to `JobNotices` (mapping `job_id -> max noticed seq`).
  - `_unnoticed_notice` and `_turn_start_job_note` also inspect active depth-0 delegation jobs for `current_conversation()` with undelivered updates (`seq > max(state.delivered_seq, notices.noticed_updates.get(job_id, 0))`).
  - For each such job: call `grant_parent_attachments(context, update_attachment_ids)`, mark delivered on `ToolJobRuntime` (`acknowledge_parent_updates(job_id, max_seq)`), record in `notices.noticed_updates`, and render a compact notice block telling the parent the running subagent sent an update/blocker (with `job_id`, `subagent_id`, message, and `att_*` manifest).
- **Idle parent (`kind="blocker"` via `tool_jobs/follow_ups.py`, `tool_jobs/runtime.py`, `orchestration/tool_job_runtime.py`, `response_runner.py`, `prompts.py`):**
  - `ToolJobRuntime`: track blocker follow-up candidates (active depth-0 non-workflow delegation jobs where `has_unseen_blocker(state)` and `can_wake_for_blocker(state, now=time.time())`, excluding jobs currently held by an active foreground wait `entry.claim is not None`!). Expose `blocker_follow_up_candidate_revisions()` and `active_blocker_jobs(key)`.
  - `tool_jobs/follow_ups.py`: add `next_blocker_follow_up_id(key, jobs)` and `blocker_follow_up_event(key, follow_up_id, ...)` (setting `source["subagent_update"] = True`), reusing `EventKind.JOB_FOLLOW_UP` and `_FOLLOW_UP_LIMIT`.
  - `orchestration/tool_job_runtime.py`: in `_admit_follow_ups`, also admit one blocker follow-up per conversation that has eligible active blocker jobs (and no ended-job follow-up already admitted for that conversation), calling `runtime.mark_blocker_woke(job.job_id, latest_seq)` so the same blocker is never re-admitted and respects `MAX_BLOCKER_WAKES_PER_TURN` + cooldown.
  - `response_runner.py`:
    - `_job_follow_up_has_work`: for `subagent_update` follow-ups (and ordinary follow-ups), check `await runtime.active_blocker_jobs(key)` (with unheld check) alongside `ended_jobs`.
    - `_job_follow_up_request`: when `subagent_update` is set (or no ended jobs exist and active blocker jobs exist), use `SUBAGENT_UPDATE_FOLLOW_UP_PROMPT` telling the parent a still-running subagent sent an urgent blocker/update (listed in `background_jobs`), without instructing it to call `job(action="collect")` on a running job.
  - `tool_jobs/consumption.py` & `custom_tools/job.py`: when a delegation job finishes and is consumed via `wait` / `collect`, authorize all `state.attachment_ids` via `grant_parent_attachments` and append any undelivered updates + handed-off artifact manifest to the rendered result.

### 5. Subagent Identity Prompts & Inherited-Thread Guard
- `prompts.py` & `agents.py`:
  - Add concise `SUBAGENT_IDENTITY_CONTEXT_TEMPLATE` (omitting *"in a Matrix chatroom"* and `_MATRIX_CONVERSATION_GUIDE`) for `delegation_depth > 0`.
  - Add a compact subagent instruction block for all `delegation_depth > 0` runs (including `persona is not None`) distinguishing delegated subagents (pointing to `notify_parent` + `attachment(action="register")`) from workflow nodes (pointing to `workflow_peers`).
- `agent_cli/context.py` & `agents.py`:
  - Add optional `subagent_context: str = ""` to `minimal_system_message(...)` (empty for depth 0 so depth-0 minimal prompts change by 0 tokens).
  - For depth > 0 minimal subagents, pass one compact line naming the caller and `mindroom-agent tools call subagent.notify_parent '{"message": "...", "kind": "update"}'`.
- `custom_tools/matrix_message.py`:
  - Add `_subagent_parent_thread_error(context, *, room_id, thread_id, new_thread, room_mode)` called in `_dispatch_action` right after `stored_intent` hydration and before `_check_rate_limit` when `action == "send"` and `(obs := running_child_run()) is not None`.
  - Resolve canonical `effective_thread_id` (using `explicit_thread_root` if `thread_id` is an explicit non-`"room"` event ID; `None` if `thread_id == "room"` or `room_mode` with no thread; otherwise `context.resolved_thread_id`).
  - If `room_id == context.room_id and not new_thread and effective_thread_id == context.resolved_thread_id`, return a self-healing error directing delegated subagents to `notify_parent` / final answer and workflow nodes to `workflow_peers.send_peer_message(to="script", ...)`.
