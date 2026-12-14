# Matrix schedule slots implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task with the skill named in **Execution**. Steps use checkbox (`- [ ]`) syntax.

**Execution:** baspowers:subagent-driven-development, with separate backend and Chat owners because a shared wire change affects execution authority.

**Goal:** Bound schedule state growth without depending on a backend archive or scanning history to resume work.

**Architecture:** Keep existing tasks at their original addresses and give each new task a generation-qualified address.
Only the opt-in historical API follows timeline pagination.
Chat projects both current types through its existing readers.

**Tech Stack:** Python, nio, FastAPI, pytest, TypeScript, matrix-js-sdk, Vitest.

**Spec:** [Reusable Matrix schedule slots](../../dev/2026-12-14-schedule-slots-design.md)

## Global constraints

Use `com.mindroom.scheduled.slot` with `v1:<slot>` and `s1_<slot>_<generation>`; both tokens are 16 URL-safe base64 characters.
Keep `com.mindroom.scheduled.task` readable and writable in place.
No new dependencies, caches, archive, migration, extra notices or dual execution.

## Review focus

- Concurrent creators must try remaining reusable addresses before growing state.
- A stale runner's first completion and retries must not overwrite a replacement or an edit.
- A forged or malformed slot must not inherit a sender, owner, pending status or revision.
- Filtered reads must not lose scheduled thread suppression, even on an empty advancing history page.
- Replacing a slot must clear the old thread's indicator and target the new generation on cancel.

### 1. Backend address, trust and lifecycle

**Files:** `src/mindroom/matrix_content_keys.py`, `src/mindroom/scheduling/{tasks,runtime,slots}.py`, `src/mindroom/custom_tools/matrix_room_threads.py`, `src/mindroom/orchestration/todo_poke_runtime.py`, `tests/scheduling_helpers.py`, `tests/test_schedule_slots.py` and adjacent scheduling tests.

**Interface:** A pure `schedule_address(task_id: str) -> tuple[str, str]` maps a logical ID to event type and key; one inverse decoder validates the slot occupant.
Keep public scheduler signatures unchanged.

- [ ] Commit `tests/fixtures/schedule-slot.json`, a valid pending event with `_` inside a token, as the shared wire example.
- [ ] Add `test_slot_reuse` (`a != b`, same address after settlement; stale reads, writes and bulk cancellation cannot affect `b`) and `test_concurrent_creators` (two tasks survive, two freed keys suffice).
- [ ] Pin wrong authors/addresses, missing owner/status/revision, mixed restore, strict filters, removed-owner power checks, approval binding and cron identity in the owning tests.
- [ ] Run `uv run --all-extras pytest tests/test_schedule_slots.py -x -n 0 --no-cov`; confirm the legacy-only implementation fails on slot identity.
- [ ] Share the physical lock across users of the address, recheck before claiming, and publish through the steward under that lock.
- [ ] Route both creation paths and all mutations through the codec; compare the pending record before every finalization and include both types in state projections.
- [ ] Run `uv run --all-extras pytest tests/test_schedul*.py tests/test_recurring_schedule_recovery.py tests/test_matrix_room_tool.py tests/test_restore_dedup.py tests/api/test_schedules_api.py -n 0 --no-cov`; verify no failures and commit.

### 2. Matrix-only settlements

**Files:** `src/mindroom/scheduling/history.py`, `src/mindroom/api/schedules.py`, `tests/api/test_schedules_api.py`, `docs/scheduling.md`.

**Interface:** Preserve `list_schedules` and its `unreadable_rooms` contract; extend the room result only for `include_cancelled=true`.

- [ ] Add `test_retained_slot_history` with overwritten, duplicate, pending, redacted and untrusted records, an empty advancing page and a repeated cursor.
- [ ] Run `uv run --all-extras pytest tests/api/test_schedules_api.py -n 0 --no-cov`; confirm the overwritten settlement is missing.
- [ ] Walk raw filtered slot events backwards, validating state envelopes and merging trusted terminal IDs behind current records; surface read errors, never old pending revisions.
- [ ] Rerun the API tests and check default lists and recovery make zero history requests; document retention and commit.

### 3. Standalone Chat reader (ship first)

**Files in mindroom-chat:** `src/app/matrix/{protocol/scheduledTaskContract,client/savedSyncScheduledTasks}.ts`, `src/app/schedules/useScheduledTaskEvents.ts`, `src/app/event-store/threads/threadScheduledStatus.ts`, `src/app/threads/{cross-room/useCrossRoomThreadIndex,all/useAllThreadsRooms}.ts` and adjacent tests.

**Interface:** `parseScheduledTaskStateEvent(event: MatrixEvent): ParsedScheduledTask | null` returns the full logical ID and rejects mismatched slots.

- [ ] Copy the backend wire fixture unchanged, test mixed legacy/slot lists, replacement between threads, untrusted senders, targeting the logical ID and pruning settled cache entries.
- [ ] Run `just test scheduledTaskContract threadScheduledStatus savedSyncScheduledTasks roomSchedules`; confirm a slot currently leaks its key as task ID.
- [ ] Subscribe to both types, keep trust filtering and project through the existing parser, including index invalidation and saved sync.
- [ ] Repeat focused tests, run `just check`, verify the room schedules flow and commit.
