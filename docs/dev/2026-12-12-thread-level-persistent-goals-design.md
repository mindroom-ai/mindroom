# Thread-Level Persistent Goals (V1)

**Date:** 2026-12-12
**Base:** `origin/main` (`8e8fd3035e72f6e54210986a954e31149736c4fd`)
**Status:** Approved design record

## 1. Goal & Problem Statement

Currently on `main`, `/goal` and approval-gated `start_goal` are strictly single-turn via `OwnerRun(OwnerRunOption.GOAL)`:

- When a newer human message arrives during an active goal and triggers mandatory mid-turn **PAUSE** (or **Steer**), `loop_hooks.py` blocks every tool call—including `complete_goal`—and ends the turn with `fulfilled=False`.
- The follow-up turn is dispatched as a new reply invocation without `SourceDisposition.GOAL`, dropping `OwnerRun` and `complete_goal` while offering `start_goal` again—even though the PAUSE/Steer prompt told the agent it would resume the task.
- An agent waiting on an external event (a `scheduler` check-in two hours later, a `watch_thread` / `watch_pr` trigger, or a long-running background job) loses goal continuity as soon as its reply ends.

**Desired behavior:** Ending a reply is not ending a goal. A goal is a durable property of a conversation, owned by one human requester and one responsible agent/team, that survives mid-turn PAUSE/Steer, supports zero-token waiting on `scheduler`/`triggers`/background jobs, and enforces strict safety and cancellation boundaries.

## 2. Prior Art & Pitfalls Avoided

- **OpenAI Codex (`ext/goal`):** Stores one persistent thread-level goal per `thread_id` in SQLite (`Active`, `Paused`, `Blocked`, `UsageLimited`, `BudgetLimited`, `Complete`), surviving follow-ups and steers, with `/goal`, `/goal pause`, `/goal resume`, `/goal edit`, `/goal clear` and agent status updates.
  - *Pitfalls we explicitly avoid:*
    - `openai/codex#24531` (user says "stop" in chat, goal keeps burning tokens) → 🛑 Stop auto-pauses atomically; unambiguous standalone owner cancel phrases deterministically pause and suppress `_STEER_CONTINUATION_LINE`; agent can call `pause_goal`.
    - `openai/codex#27894` / `#34602` (transient steer notes mutate or replay as permanent goal requirements) → agent cannot edit `objective`; steer messages stay normal conversation history.
    - No scheduled/event wakeups for `Blocked` goals in Codex → MindRoom adds a first-class `waiting` state that parks at 0 token burn and wakes automatically on eligible `scheduler`, `triggers`, and `JOB_FOLLOW_UP` events.
- **MindRoom `thread-goal-plugin`:** Stores a passive 160-char string in Matrix room state (`com.mindroom.thread.goal`) for prompt enrichment. Matrix room state is **not** reused as execution authority (power-level failures, room-visible objectives, LWW races, no atomic transaction with 🛑 Stop). Native V1 stores authoritative state in `EventJournalStore`; V2 can publish a read-only Matrix projection for MindRoom Chat UI and retire the plugin separately.

## 3. Storage & Scope

- **Canonical scope key:** `(room_id, thread_key)` matching `MessageTarget.lifecycle_key`, where `thread_key = resolved_thread_id or ""` (empty string sentinel for room mode).
- **One open goal per conversation:** Ownership is recorded in columns (`owner_entity`, `owner_entity_kind`, `requester_id`), not as separate goal slots per agent. Other agents and other humans may converse in the same thread without inheriting goal mode.
- **Backend:** New `conversation_goals` table inside the existing `EventJournalStore` (`src/mindroom/event_journal/goals.py` + `schema.py` + `store.py` + `replies.py`).
  - Supports SQLite and PostgreSQL out of the box.
  - Allows `event_journal/replies.py:_apply_stop()` to pause the bound goal in the **exact same transaction** as 🛑 Stop (`USER_STOP`).
  - Conditional compare-and-swap writes (`WHERE room_id=? AND thread_key=? AND goal_id=? AND revision=?`) prevent stale updates without a new in-memory lock service.

### Schema (`conversation_goals`)

```sql
CREATE TABLE IF NOT EXISTS conversation_goals (
    room_id TEXT NOT NULL,
    thread_key TEXT NOT NULL,
    goal_id TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    objective TEXT NOT NULL,
    status TEXT NOT NULL,                   -- 'active' | 'waiting' | 'paused' | 'completed'
    outcome TEXT,                           -- NULL while open; 'achieved' | 'partial' | 'blocked'
    reason TEXT,                            -- wait_reason or pause_reason
    owner_entity TEXT NOT NULL,
    owner_entity_kind TEXT NOT NULL,        -- 'agent' | 'team'
    requester_id TEXT NOT NULL,             -- canonical human Matrix ID
    origin_invocation TEXT,                 -- idempotency fence for approval/start replay
    bound_reply_id TEXT,                    -- current or last reply event/span ID
    automatic_wakes_used INTEGER NOT NULL DEFAULT 0,
    consecutive_empty_replies INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    PRIMARY KEY (room_id, thread_key)
);
```

- `objective`: verbatim trimmed text, bounded to ≤ 4,000 characters, immutable to the agent.
- **Open goal:** `status in {'active', 'waiting', 'paused'}`.
- **Reusable slot:** no row exists OR `status == 'completed'`.

## 4. State Machine & Transitions

Four states (absence = no goal):

| State | Meaning |
|---|---|
| `active` | Authorized goal is live; eligible owner turns project `OwnerRun` and continue until completed, waited, paused, or interrupted. |
| `waiting` | Parked awaiting an external event (`scheduler`, `triggers`, `JOB_FOLLOW_UP`, or direct owner reply). **Zero token burn while idle.** |
| `paused` | Halted (`user_command`, `user_stop`, `user_cancelled`, `blocked`, `budget_limit`, `step_limit`, `wake_limit`, `turn_error`, `empty_replies`). **Never auto-resumes.** |
| `completed` | Terminal (`outcome`: `achieved` \| `partial` \| `blocked`). Retained for inspection until replaced or cleared. |

### Transition Rules

1. **`/goal <objective>`** (model-bearing `SourceDisposition.GOAL`; physical human sender, coalescing barrier):
   - Absent or `completed` → creates `active` row (`goal_id=uuid4()`, `revision=1`) and runs immediately in goal mode.
   - Open goal exists → refuses with a concise conflict message (no model call).
2. **`/goal`** (zero-LLM `CommandType.GOAL(action="status")`):
   - Displays status, objective, owner, requester, reason, and automatic wakes used (or usage hint if absent).
3. **`/goal pause`** (zero-LLM, exact match; requester or room/platform admin):
   - `active` or `waiting` → `paused(user_command)`, bumps `revision`. A running turn sees the status/revision change in `continue_after_text` and stops cleanly.
4. **`/goal resume`** (model-bearing `SourceDisposition.GOAL_RESUME`, exact match; **requester only**):
   - `paused` or `waiting` → `active`, clears `reason`, resets `automatic_wakes_used=0` and `consecutive_empty_replies=0`, bumps `revision`, auto-targets `owner_entity`, and runs immediately.
5. **`/goal edit <text>`** (zero-LLM; **requester only**):
   - Open goal → replaces `objective` and bumps `revision` (keeps current status). If a turn is running right now, `continue_after_text` sees `store_revision > observed_revision` and injects a one-shot tail notice without busting the system prefix cache.
6. **`/goal clear`** (zero-LLM, exact match; requester or room/platform admin):
   - Deletes the row; any running turn stops cleanly on next check.
7. **Exact subcommand grammar:** Only exact `/goal`, `/goal pause`, `/goal resume`, `/goal clear`, and `/goal edit <text>` match controls. Natural text like `/goal pause the staging deploy and check logs` starts a goal.
8. **Approved `start_goal(goal)`** (`START_GOAL_TOOL_OFFER`, `ToolGate.CONFIRM`, `require_explicit_approval=True`, solo call):
   - Offered only when no open goal exists on `(room_id, thread_key)` and the turn is an eligible human Matrix turn.
   - On approval, atomically inserts/replaces a non-open slot in `conversation_goals` (idempotent on `origin_invocation` for crash replay). If a concurrent `/goal` opened a goal while the card waited, `start_goal` fails cleanly without overwriting it.
9. **`complete_goal(status="achieved"|"partial"|"blocked", summary=None)`** (direct-only active tool):
   - Atomic CAS `active -> completed(outcome=status)` on `(room_id, thread_key, goal_id)`. Marks `OwnerRun.fulfilled=True` (`goal_action="complete"`), frees the slot for future goals.
10. **`wait_goal(reason)`** (direct-only active tool, **solo-call enforced**):
    - Atomic CAS `active -> waiting(reason=reason)` on `(room_id, thread_key, goal_id)`. Marks `OwnerRun.fulfilled=True` (`goal_action="wait"`), lets the agent send a checkpoint reply and drop to 0 token burn.
    - Solo-call enforcement prevents batching `[scheduler/trigger(create), wait_goal]` where creation fails yet `wait_goal` parks the goal with nothing scheduled.
11. **`pause_goal(reason)`** (direct-only active tool):
    - Atomic CAS `active -> paused(reason=reason)` on `(room_id, thread_key, goal_id)`. Marks `OwnerRun.fulfilled=True` (`goal_action="pause"`). Used when the user cancels/switches tasks in natural chat or on a genuine human-blocked impasse.
12. **Mid-turn PAUSE / Steer (same requester):**
    - Turn 1 yields cleanly without needing `complete_goal` (status stays `active`).
    - Follow-up turn from `goal.requester_id` to `goal.owner_entity` automatically projects `OwnerRun` for the same `goal_id` and `objective`, offering `complete_goal`, `wait_goal`, `pause_goal`.
    - Transient steer messages remain in conversation history and **never** mutate `goal.objective`.
13. **Unambiguous standalone cancellation from owner:**
    - Unambiguous standalone owner cancel phrases (e.g. `"stop"`, `"cancel goal"`, `"stop the goal"`, `"never mind"`) while `active` or `waiting` deterministically transition to `paused(user_cancelled)` before running the model and suppress `_STEER_CONTINUATION_LINE` ("carry on").
14. **Different human / different agent / subagents:**
    - Never project `OwnerRun`, never receive goal tools, never mutate the goal.
15. **🛑 Stop (`USER_STOP`):**
    - Atomically transitions the bound open goal to `paused(user_stop)` in `event_journal/replies.py:_apply_stop()` (and when a paused approval hits `ApprovalFailureKind.USER_STOP`).
16. **Limits, errors, empty replies, shutdown/recovery:**
    - Exhausted run/cost/step/model limits or terminal turn failure (`Failed(...)`) → `paused(reason)` immediately; never spawns another autonomous turn.
    - Consecutive empty replies (excluding clean steer/silent wait) → `paused(empty_replies)` at `>= 2` (or `>= 1` on automated wake). Reset on progress.
    - Orderly shutdown / hot-reload (`current_task_is_process_shutdown()`, `sync_restart`) → **never** pauses. On restart, `recover_interrupted_turn` reconciles recovered `OwnerRun` against `conversation_goals` (resuming if still `active` for the same `goal_id`, or settling if already transitioned/paused/cleared).

## 5. Safe Wake-Up Admission (`scheduler`, `triggers`, `JOB_FOLLOW_UP`)

A turn in `(room_id, thread_key)` for `entity_name` may project an `active` goal or atomically transition `waiting -> active` **iff ALL hold**:

1. Row exists and `status in {'active', 'waiting'}` (never `paused`, never `completed`).
2. `entity_name == goal.owner_entity` and `delegation_depth == 0`.
3. `origin.requester_kind is SenderKind.USER` and canonical `origin.requester_id == goal.requester_id`.
4. `not origin.restrictions.no_tools` (excludes `draft_only` triggers and untrusted `DENY_ALL` webhooks) and `TurnRestrictions.combine()` remains monotonic.
5. Allowed `TurnIntent`:
   - **Interactive human turn** (`origin.may_answer_interactive_prompt`): allowed for both `active` and `waiting` (owner replying directly while `waiting` wakes `waiting -> active` naturally).
   - **Automated wakes** (`waiting -> active` or `active` continuation; **threaded conversations `thread_id is not None` only** so unrelated room-mode crons cannot collide):
     - `TurnIntent.SCHEDULED_FIRE` with `TurnTrust.TRUSTED_INTERNAL` and `scheduled_history_budget.limit != 0` (excludes `pre_approved_call` single-tool schedules), OR
     - `TurnIntent.EXTERNAL_TRIGGER` with `TurnTrust.TRUSTED_INTERNAL` (excludes `script_check_health` notices), OR
     - `TurnIntent.JOB_FOLLOW_UP` (background subagent/workflow/shell job completion).
   - Explicitly excluded: `HOOK_MESSAGE`, `HOOK_DISPATCH`, `MANAGED_MESSAGE`, `ROUTER_NOTICE`, `thread_summary`, and any non-human/untrusted trigger.
6. **Automatic-wake cap:** Automated wakes check `automatic_wakes_used < max_automatic_wakes` (default **10** per explicit `/goal` start or `/goal resume`, configurable). If exhausted, atomically transition to `paused(wake_limit)` and reply with a concise notice directing the user to `/goal resume`. Silent wakes (`origin.silent`) are allowed so polling check-ins can call `wait_goal` and emit `NO_REPLY` quietly when not ready.

## 6. Prompt, Cache, & `OwnerRun` Design

- **Keep `OwnerRun` as the ephemeral per-turn projection**, adding optional `goal_id: str | None = None`, `goal_revision: int | None = None`, and `goal_action: Literal["complete", "wait", "pause"] | None = None`. Stateless `headless.py --goal` continues working with `goal_id=None`.
- **Cache-safe standing transient turn context:** Move goal enrichment from `system_enrichment_items` (system prefix, before conversation history) to `OwnerRunEffects.transient_enrichment` (`cache_policy="volatile"`, `persist=False`, `minimal_required=True`) rendered via `transient_turn_messages` at the **tail** of the request (after replayed history, immediately before the current prompt).
  - Zero prefix-cache invalidation when goals start, edit, wake, or complete.
  - Zero history bloat (`is_turn_context=True` stripped before persisting runs).
  - Automatic survival across mid-turn compaction (`history/mid_turn_compaction.py` retains standing turn context verbatim) and cross-turn compaction (re-read from `conversation_goals` on every eligible turn).
  - Wrap the objective in explicit untrusted task-data framing (`<objective>...</objective>`) so prompt text never overrides system rules.
- **Anti-forgery:** `complete_goal`, `wait_goal`, and `pause_goal` are native `OwnerToolOffer` closures bound to `(room_id, thread_key, goal_id)` from trusted runtime state (never model arguments), recognized by native receipt + entrypoint identity rather than prose or metadata alone. `history/summary_input.py` continues excluding internal goal metadata keys.

## 7. Rejected Paths & V2 Boundary

- **Rejected:** Matrix room state as execution authority (power levels, LWW races, no atomic Stop transaction).
- **Rejected:** Adding `goal_wait=True` + custom wake markers inside `scheduler`/`triggers`/`router` (+250 LOC across 10 files, blocks `watch_pr`, `JOB_FOLLOW_UP`, and fallback timer + trigger pairs).
- **Rejected:** Blanket auto-inheritance across users/agents/Stop or agent-editable objectives.
- **Deferred to V2:** MindRoom Chat UI progress pill/buttons (via read-only Matrix projection `io.mindroom.thread_goals`), retiring `thread-goal-plugin`, and cumulative multi-turn USD/token goal budgets.

## 8. Verification Plan

- Unit + integration tests covering:
  - Golden path: approved `start_goal` → mandatory PAUSE → same-owner follow-up retains `complete_goal` → `wait_goal` → restart → authorized scheduler/trigger/job wake → `complete_goal(achieved)` with 0 model calls while waiting.
  - Commands: `/goal`, `/goal <obj>`, `/goal pause`, `/goal resume`, `/goal edit`, `/goal clear`, exact subcommand grammar, authorization boundaries (requester vs admin vs other user).
  - Safety: 🛑 Stop atomic pause, standalone natural-language cancellation suppressing carry-on, different human / different agent / subagent / `no_tools` trigger / `pre_approved_call` cron / wake-cap exhaustion, concurrent `/goal` vs pending `start_goal` approval card, shutdown/hot-reload preserving `active` & `waiting`, prefix-cache stability (system prefix unchanged across goal lifecycle).
- `tach check --dependencies --interfaces`, `ruff check`, `ruff format --check`, and targeted pytest suite on an eligible non-M5/M2 remote host.
