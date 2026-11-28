# Subagent-to-Parent Channel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task with the skill named in **Execution**. Steps use checkbox (`- [ ]`) syntax.

**Execution:** `baspowers:subagent-driven-development` — delegated to `sol@xhigh` (`minimal=True`) per repository delegation rules, followed by independent full-diff reviews by `opus` and `astra`.

**Goal:** Give non-workflow subagents a private child→parent channel (`subagent.notify_parent`) with mid-run delivery across waiting/active/idle parents and cross-turn `att_*` artifact handoff, paired with subagent prompt identity and a single inherited-thread guard in `matrix_message`.

**Architecture:** A pure leaf module (`delegation/parent_updates.py`) owns update/blocker state, formatting, and validated `att_*` granting; a runtime-bound `SubagentParentTools` (`custom_tools/subagent_parent.py`, mirroring `WorkflowPeerTools`) records updates into `ChildRunObservation` and (for depth-1 managed jobs only) `job.adapter["parent_channel"]`; existing `ToolJobRuntime.wait`, `tool_jobs/notices.py`, and `EventKind.JOB_FOLLOW_UP` deliver updates/blockers mid-run without adding any parent tool or DB migration.

**Tech Stack:** Python 3.13+, `asyncio`, `pytest`, `tach`, `ruff`, `ty`, `privata`.

**Spec:** `docs/baspowers/specs/2026-11-28-subagent-parent-channel-design.md`

## Global Constraints
- Soft size target: keep net production additions concise (~350–480 LOC across `src/`) and tests ~1:1 focused on real user flows and invariants (not mock-permutation sprawl).
- Zero new top-level parent tools; zero SQLite schema migrations; zero `DelegationChild` `LEGACY_COMPAT` changes; zero tool denylists.
- Zero token additions to `delegation_depth == 0` `minimal_system_message` or depth-0 `MatrixMessageTools` behavior.
- `SubagentParentTools` is built only when `running_child_run() is not None` and `obs.child.workflow_run_id is None` (mutually exclusive with `WorkflowPeerTools`), runs inline/natively (`wait_mode -> "native"`, `approval_can_run_as_job -> False`), and authorizes via `matches_caller(owner)` in `ToolJobService`.
- Nested subagents (`obs.parent is not None`) must NEVER read or mutate an outer depth-1 `current_job_id()`.
- `notify_parent` accepts `attachment_ids` only (max 5, validated in child context + retained storage + conversation scope), never raw file paths.
- `child_tool_runtime_context` isolates `runtime_attachment_ids=list(context.runtime_attachment_ids)`; parents receive child `att_*` IDs only via `grant_parent_attachments` upon authorized delivery/collect.
- Every commit ends with trailer `Assisted-by: MindRoom DevAgent:openai/gpt-6.2-sol <https://github.com/mindroom-ai/mindroom>`.
- Run tests/lints/typechecks on remote hosts (`basnijholt-macbook-pro-m5` / `basnijholt-macbook-pro-m5-2` for tach/privata/ruff/ty; Linux `dev-lxc` for pytest), never heavily on `pc`.

## Review Focus
1. **Nested depth-2 child inside a depth-1 managed job:** calling `notify_parent(kind="blocker")` from depth 2 must NEVER wake or mutate the outer depth-1 `BackgroundJob`; it must record on the depth-2 `ChildRunObservation` and return only to its immediate depth-1 parent.
2. **Cross-turn background `att_*` authorization & isolation:** a child calling `attachment(action="register", path=...)` without `notify_parent` must NOT leak that `att_*` into the parent's `runtime_attachment_ids`; a child passing that `att_*` to `notify_parent` MUST make it readable by the parent in a later fresh turn (where `ToolRuntimeContext.attachment_ids == ()`) and reject missing/foreign-scope/turn-only IDs.
3. **Routine update after unread blocker:** recording `kind="update"` after an undelivered `kind="blocker"` (even past `MAX_RETAINED_UPDATES`) must NEVER prune or mask the unread blocker.
4. **Idle blocker wake bounds & active-wait exclusion:** a blocker while a foreground `run_subagent` wait is actively holding `entry.claim` must release that wait without also spawning a duplicate idle `JOB_FOLLOW_UP`; repeated blockers while idle must coalesce and stop after `MAX_BLOCKER_WAKES_PER_TURN = 3` (and respect cooldown + waiting human messages).
5. **Inherited-thread `matrix_message` guard edge cases:** must block `action="send"` when targeting the inherited parent thread via omitted `thread_id`, explicit root `thread_id`, explicit reply event ID inside the parent thread, inherited room timeline (`resolved_thread_id is None`), attachment-only sends, `recipient=parent_name`, and `idempotency_key` retries — while still allowing `action="read"`, `new_thread=True`, another thread, another room, and depth-0 calls.

---

### Task 1: Leaf State Module, `SubagentParentTools`, Authority & Isolation
**Files:**
- Create: `src/mindroom/delegation/parent_updates.py`
- Create: `src/mindroom/custom_tools/subagent_parent.py`
- Modify: `src/mindroom/delegation/lifecycle.py` (add `parent_channel` on `ChildRunObservation`; isolate `runtime_attachment_ids` in `child_tool_runtime_context`)
- Modify: `src/mindroom/delegation/direct.py` & `src/mindroom/delegation/execution.py` (grant handed-off `att_*` & append manifest on inline/direct return)
- Modify: `src/mindroom/delegation/continuation.py` (carry `parent_channel` across restart continuation)
- Modify: `src/mindroom/agents.py` (attach `SubagentParentTools.build` beside `WorkflowPeerTools.build`)
- Modify: `src/mindroom/tool_jobs/execution.py` (add `SubagentParentTools` beside `WorkflowPeerTools`)
- Modify: `src/mindroom/orchestration/tool_job_runtime.py` (authorize `SubagentParentTools` via `matches_caller`)
- Modify: `tach.toml` (declare `mindroom.delegation.parent_updates` and `mindroom.custom_tools.subagent_parent` + exact edges)
- Test: `tests/test_subagent_parent_channel.py`

**Interfaces:**
- Produces in `mindroom.delegation.parent_updates`:
  - `PARENT_CHANNEL_KEY`, `MAX_PARENT_UPDATE_CHARS`, `MAX_RETAINED_UPDATES`, `MAX_ATTACHMENTS_PER_NOTIFY`, `MAX_BLOCKER_WAKES_PER_TURN`, `BLOCKER_WAKE_COOLDOWN_SECONDS`
  - `ParentUpdate`, `ParentChannelState`
  - `record_parent_update(...)`, `undelivered_updates(...)`, `latest_blocker_seq(...)`, `has_unseen_blocker(...)`, `can_wake_for_blocker(...)`, `mark_delivered(...)`, `mark_blocker_woke(...)`
  - `parse_parent_channel(...)`, `serialize_parent_channel(...)`
  - `format_parent_updates(...)`, `format_artifact_manifest(...)`, `grant_parent_attachments(...)`
- Produces in `mindroom.custom_tools.subagent_parent`:
  - `SubagentParentTools(Toolkit)` with `build(*, enabled: bool) -> SubagentParentTools | None`, `matches_caller(owner: ToolExecutionIdentity) -> bool`, `notify_parent(message="", attachment_ids=None, kind="update") -> str`

- [ ] **Step 1:** Write failing unit tests in `tests/test_subagent_parent_channel.py` covering:
  - `ParentChannelState` recording, redaction, pruning without dropping unread blockers, deduplicated `attachment_ids`, serialization round-trip.
  - `SubagentParentTools.build` attaches to delegated subagents (standard & minimal), omits depth-0 agents and workflow nodes (`workflow_run_id is not None`).
  - `notify_parent` validates input, rejects non-retained/foreign-scope/missing `att_*` IDs, records on `ChildRunObservation`.
  - Child `attachment(action="register")` without `notify_parent` does NOT leak into parent's `runtime_attachment_ids`; child passing `att_*` to `notify_parent` DOES authorize parent to read it on inline return.
  - Depth-2 nested child records only to its immediate depth-1 parent and never mutates an outer depth-1 managed job.
- [ ] **Step 2:** Implement `parent_updates.py`, `subagent_parent.py`, lifecycle/direct/execution/continuation/agents/tool_jobs wiring, and `tach.toml` entries.
- [ ] **Step 3:** Run targeted pytest on Linux `dev-lxc` and tach/privata/ruff/ty on M5. Commit Task 1.

---

### Task 2: Mid-Run Delivery Across Foreground Wait, Active Parent Notices, Idle Blocker Wakes, and `job` Collection
**Files:**
- Modify: `src/mindroom/tool_jobs/runtime.py` (`record_parent_update`, `acknowledge_parent_updates`, `mark_blocker_woke`, `active_parent_update_jobs`, `active_blocker_jobs`, `blocker_follow_up_candidate_revisions`, early `blocker` release in `wait`, `format_job_handle` & `job_summary` fields)
- Modify: `src/mindroom/tool_jobs/notices.py` (deliver undelivered active subagent updates in `job_notice_hook` and `_turn_start_job_note`, deduped by `(job_id, seq)`, granting `att_*`)
- Modify: `src/mindroom/tool_jobs/follow_ups.py` (`next_blocker_follow_up_id`, `blocker_follow_up_event`, `is_subagent_update_follow_up`)
- Modify: `src/mindroom/orchestration/tool_job_runtime.py` (admit idle blocker follow-ups in `_admit_follow_ups` when no foreground waiter holds the job, respecting `MAX_BLOCKER_WAKES_PER_TURN` + cooldown)
- Modify: `src/mindroom/response_runner.py` (`_job_follow_up_has_work` and `_job_follow_up_request` supporting `SUBAGENT_UPDATE_FOLLOW_UP_PROMPT`)
- Modify: `src/mindroom/prompts.py` (add `SUBAGENT_UPDATE_FOLLOW_UP_PROMPT`)
- Modify: `src/mindroom/tool_jobs/consumption.py` & `src/mindroom/custom_tools/job.py` (grant handed-off `att_*` and render artifact manifest on `wait`/`collect`/`list` + running handle receipt)
- Modify: `src/mindroom/tool_jobs/execution.py` (grant handed-off `att_*` when receiving a running job handle from early blocker release)
- Modify: `tach.toml` (add exact edges for `mindroom.delegation.parent_updates`)
- Test: `tests/test_subagent_parent_channel.py` (extend with end-to-end delivery tests)

**Interfaces:**
- Consumes: Task 1 `mindroom.delegation.parent_updates` and `SubagentParentTools`.
- Produces on `ToolJobRuntime`:
  - `async def record_parent_update(self, job_id: str, *, delegation_id: str, message: str, attachment_ids: Sequence[str], kind: Literal["update", "blocker"]) -> ParentUpdate | None`
  - `async def acknowledge_parent_updates(self, job_id: str, up_to_seq: int) -> None`
  - `async def mark_blocker_woke(self, job_id: str, up_to_seq: int) -> None`
  - `async def active_parent_update_jobs(self, key: ConversationKey) -> tuple[BackgroundJob, ...]`
  - `async def active_blocker_jobs(self, key: ConversationKey) -> tuple[BackgroundJob, ...]`
  - `def blocker_follow_up_candidate_revisions(self) -> dict[FollowUpKey, int]`

- [ ] **Step 1:** Write failing tests in `tests/test_subagent_parent_channel.py` covering:
  - Foreground managed `run_subagent`: `kind="update"` does NOT break wait; `kind="blocker"` releases wait early with running job handle + blocker note while child keeps running (and does not also spawn an idle follow-up).
  - Active parent with background child: `job_notice_hook` surfaces `update` and `blocker` at the next tool-batch boundary once per `seq`, authorizes `att_*`, and `job(action="list")` shows the update.
  - Idle parent with background child: `kind="update"` does NOT wake idle parent; `kind="blocker"` admits one `JOB_FOLLOW_UP` with `SUBAGENT_UPDATE_FOLLOW_UP_PROMPT`, coalesces/caps at `MAX_BLOCKER_WAKES_PER_TURN = 3`, and gives way to waiting human messages.
  - **Key acceptance test:** minimal child registers a PNG via `attachment(action="register")` and calls `notify_parent`, original parent turn ends, and a fresh follow-up parent turn collects the job and opens the PNG (`attachment(action="get", view=True)`) with zero Matrix sends/uploads.
- [ ] **Step 2:** Implement `runtime.py`, `notices.py`, `follow_ups.py`, `tool_job_runtime.py`, `response_runner.py`, `prompts.py`, `consumption.py`, `job.py`, `execution.py`, and `tach.toml`.
- [ ] **Step 3:** Run targeted pytest (`test_subagent_parent_channel.py`, `test_tool_job_*.py`, `test_background_delegation.py`, `test_delegation_minimal_mode.py`) on Linux `dev-lxc` and gates on M5. Commit Task 2.

---

### Task 3: Subagent Identity Prompts, Minimal Bootstrap, Inherited-Thread `matrix_message` Guard, and Docs
**Files:**
- Modify: `src/mindroom/prompts.py` (add `SUBAGENT_IDENTITY_CONTEXT_TEMPLATE`)
- Modify: `src/mindroom/agent_cli/context.py` (add optional `subagent_context: str = ""` to `minimal_system_message`)
- Modify: `src/mindroom/agents.py` (pass subagent identity & instructions for depth > 0 in standard, persona, and minimal builds; keep depth 0 unchanged)
- Modify: `src/mindroom/custom_tools/matrix_message.py` (add `_subagent_parent_thread_error` in `_dispatch_action`)
- Modify: `tach.toml` (add `mindroom.delegation.lifecycle` edge to `mindroom.custom_tools.matrix_message`)
- Modify: `docs/tools/agent-orchestration.md` & `docs/tools/matrix-message.md` (document `subagent.notify_parent` and inherited-thread send guard)
- Test: `tests/test_subagent_parent_channel.py` & `tests/test_matrix_message_tool.py` & `tests/test_delegation_minimal_mode.py`

**Interfaces:**
- Consumes: `running_child_run()` from `mindroom.delegation.lifecycle`.
- Produces:
  - `minimal_system_message(..., subagent_context: str = "") -> str` (backward-compatible default `""`).
  - Self-healing refusal in `MatrixMessageTools._dispatch_action` for inherited-conversation sends by subagents/workflow nodes.

- [ ] **Step 1:** Write failing tests covering:
  - Standard, authored-persona, and minimal subagent prompts include caller-scoped subagent identity + `notify_parent` (or `workflow_peers` for workflow nodes), while depth-0 standard & minimal prompts are byte-for-byte unchanged.
  - `MatrixMessageTools` refuses `action="send"` from a subagent targeting the inherited conversation across all 6 variants (omitted `thread_id`, explicit root `thread_id`, explicit reply event ID inside parent thread, inherited room timeline, attachment-only send, `recipient=caller`, and `idempotency_key` retry) before rate limit / upload / send, pointing to `notify_parent` (or `workflow_peers` for workflow nodes).
  - `MatrixMessageTools` still allows subagent `action="read"`, `new_thread=True`, a different `thread_id`, a different `room_id`, and top-level `delegation_depth == 0` sends.
- [ ] **Step 2:** Implement prompt updates, `matrix_message.py` guard, `tach.toml`, and docs.
- [ ] **Step 3:** Run full relevant pytest suite on Linux `dev-lxc` and all 5 static gates (`tach`, `privata`, `ruff check`, `ruff format --check`, `ty check`) on M5. Commit Task 3.
