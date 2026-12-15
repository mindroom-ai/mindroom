# Schedule upgrade implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task with the skill named in **Execution**. Steps use checkbox (`- [ ]`) syntax.

**Execution:** baspowers:subagent-driven-development — the storage cutover needs independent review for lost or duplicated deliveries.

**Goal:** Convert pending schedules automatically on room restore; stop executing jobs at legacy addresses.

**Architecture:** A removable converter feeds the existing slot runtime. Keep the old execution identity for already-issued effects, not as a second storage address.

**Tech Stack:** Python, asyncio, nio, Matrix state, pytest.

**Spec:** [Schedule upgrade](../../dev/2026-12-15-schedule-upgrade-design.md)

## Global constraints

- Keep the existing Chat contract and workflow serialization. No new service, index, CLI, approval or local storage version.
- Use current state, verified senders and the existing scheduler locks and writer. Never move settled history.

## Review focus

1. A timeout after either write must not lose work or create another runner.
2. Old handles must never mutate a replacement after slot reuse.
3. A cron checkpoint or approval must keep its original identity.
4. A restored room can have several bots, a late steward or no permitted writer.
5. A redacted, untrusted, mismatched or changed candidate must not get promoted.

---

### Task 1: Cut over pending work at the restore boundary

**Files:** `src/mindroom/scheduling/legacy_*.py` (conversion), `slots.py` (addressing), `tasks.py` (state IO and mutation), `runtime.py` and `ownership.py` (restore and execution); `tests/test_scheduled_task_runtime.py`, `tests/test_schedule_slots.py`, `tests/test_scheduled_tool_approval.py`, `tests/test_recurring_schedule_recovery.py` and their shared helpers. Check the API, thread lists and todo suppression as sibling callers.

**Interfaces:** Keep `ScheduledTaskRuntime.restore_room(bot: AgentBot, room_id: str) -> int` and `schedule_address(task_id: str) -> tuple[str, str]` for normal slots. One converter maps `(room_id: str, old_id: str)` deterministically to a full slot ID. Migration accepts only a verified legacy candidate and returns the current slot record for restoration or `None` when no work can safely start.

- [ ] Use the existing Matrix fixture to test `assert await runtime.restore_room(bot, room_id) == 1`, `assert len(pending_slots) == 1`, `assert not pending_sources`, then `assert writes_after_restart == writes_after_upgrade`. Run the new test on the base and confirm it fails on the missing move.
- [ ] Exercise both write failures, stale snapshots, two restorers, a newer edit, cancellation then reuse, forged state, unready and unauthorized writers. Assert no overwritten successor, duplicate runner or suppressed unrelated job. Assert original approval, delivery and checkpoint identities and test cancellation with both handles.
- [ ] Implement the spec using existing decoding, full-event reads, persistence and generation checks. Remove old operational paths; retain opt-in historical display. Update `docs/scheduling.md`, `docs/architecture/migrations.md` and generated references as needed.
- [ ] Run `uv run --all-extras pytest tests/test_*schedul*.py tests/api/test_schedules_api.py -n 0 --no-cov` plus the affected sibling checks. Expect no failures. Run repository static gates and commit the tested change.

### Task 2: Prove the bridge on a disposable homeserver

**Files:** No production changes. Use `scripts/live.py` in the development superproject and the committed backend worktree.

**Interfaces:** Observe Matrix current state and delivered triggers, not the model's description of them.

- [ ] Seed trusted pending one-time and cron events, a settled record and a native slot. Start the backend, restart it, reload one bot and cancel a migrated task. Check one generation per source, unchanged settled state, one due delivery and no legacy pending writes. Tear down the isolated stack.
