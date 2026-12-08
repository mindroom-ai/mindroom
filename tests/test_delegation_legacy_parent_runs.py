"""Startup can bind legacy pauses from primary-owned journal cards and subagent handles alone."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Literal
from unittest.mock import patch

import pytest

from mindroom.config.agent import TeamConfig
from mindroom.constants import subagent_sessions_dir, tracking_dir
from mindroom.delegation import legacy_parent_runs
from mindroom.delegation.legacy_parent_runs import backfill_legacy_subagent_parent_runs
from mindroom.delegation.recovery import cancel_approval_delegations
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.store import EventJournalStore
from mindroom.history.types import HistoryScope
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.session_storage.store import ConversationStore
from tests.approval_continuation_helpers import approval_continuation
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    approval_calls_for,
    approval_executor,
    registered_report_tool,
    respond,
    respond_team,
    resume,
    resume_team,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.reply_span_helpers import paused_for_approval
from tests.test_delegation_execution import _child_script, _config, _leader_identity

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.event_journal.approval_continuations import ApprovalContinuation


@asynccontextmanager
async def _open_journal(path: Path) -> AsyncIterator[EventJournalStore]:
    store = EventJournalStore.open_sqlite(path)
    try:
        yield store
    finally:
        await store.close()


async def _save_pause(store: EventJournalStore, continuation: ApprovalContinuation) -> ApprovalContinuation:
    principal = store.principal(continuation.approval_id)
    [source] = continuation.sources.pending_event_ids
    await principal.admit(
        InboundEvent(
            event_id=source,
            room_id=continuation.room_id,
            thread_id=continuation.thread_id,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=continuation.requester_id,
            origin_server_ts=1,
            source={"event_id": source, "content": {"body": "Delegate"}},
        ),
    )
    stored = await paused_for_approval(principal, continuation)
    assert stored is not None
    return stored


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "action"),
    [
        ("agent", "approve"),
        ("agent", "cancel"),
        ("nested", "approve"),
        ("nested", "cancel"),
        ("team", "approve"),
        ("team", "cancel"),
        ("agent", "unreferenced"),
        ("agent", "conflicting"),
    ],
)
async def test_startup_backfills_only_legacy_waits_named_by_the_journal(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: Literal["agent", "nested", "team"],
    action: Literal["approve", "cancel", "unreferenced", "conflicting"],
) -> None:
    """A restart restores referenced legacy waits, without guessing bindings for any other handle."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    is_team = kind == "team"
    entity = "squad" if is_team else "leader"
    if is_team:
        config.teams = {entity: TeamConfig(display_name="Squad", role="Delegate", agents=["leader"], mode="coordinate")}
        entity_ids(config, paths)
    identity = replace(_leader_identity(), agent_name=entity)
    owner = _delegate_runtime_context(config, paths, execution_identity=identity, agent_name=entity).execution_identity
    assert owner is not None
    ScriptedAgents(
        {
            "leader": ScriptedModel(
                [calls(tool_call("run_subagent", "delegate", agent_name="code", task="Report")), answer("Leader done")],
            ),
            "code": ScriptedModel(_child_script(nested=kind == "nested", retry=False, siblings=1)),
        },
        team=ScriptedModel(
            [
                calls(tool_call("delegate_task_to_member", "member", member_id="leader", task="Work")),
                answer("Team done"),
            ],
        ),
    ).install(monkeypatch)
    options = {"config": config, "runtime_paths": paths, "identity": identity}
    with registered_report_tool() as report:
        reply = respond_team if is_team else respond
        paused = await reply(entity, "Delegate", run_id="parent-run", **options)
        assert isinstance(paused, PausedAttempt)
        cards = approval_calls_for(paused, default_agent="code", toolkit_names={"write_report": "report"})
        continuation = approval_continuation(
            run_id=paused.run_id,
            session_id=paused.session_id,
            entity_kind="team" if is_team else "agent",
            entity_name=entity,
            team_member_names=("leader",) if is_team else (),
            history_scope=HistoryScope(kind="team" if is_team else "agent", scope_id=entity),
            execution_identity=owner,
            requester_id=owner.requester_id,
            room_id=owner.room_id,
            thread_id=owner.thread_id,
            delegation_storage_bindings=paused.delegation_storage_bindings,
            calls=cards,
            state="waiting",
        )
        handles = {path: json.loads(path.read_text()) for path in subagent_sessions_dir(paths).glob("*.json")}
        assert len(handles) == (2 if kind == "nested" else 1)
        for path, payload in handles.items():
            legacy = {key: value for key, value in payload.items() if key != "parent_run_id"}
            path.write_text(json.dumps(legacy))
        before = {path: path.read_bytes() for path in handles}

        journal_path = tmp_path / "journal.db"
        async with _open_journal(journal_path) as store:
            if action != "unreferenced":
                continuation = await _save_pause(store, continuation)
            if action == "conflicting":
                await _save_pause(
                    store,
                    replace(
                        continuation,
                        approval_id="other-approval",
                        run_id="unrelated-run",
                        response_event_id="$other",
                    ),
                )
                # The conflicting claim is on a later page and must still prevent any backfill for the handle.
                monkeypatch.setattr(legacy_parent_runs, "_PAGE_SIZE", 1)
        async with _open_journal(journal_path) as store:
            assert await store.hold_exclusively("install")
            with patch.object(
                ConversationStore,
                "get_run",
                side_effect=AssertionError("Backfill read conversation DB"),
            ):
                await backfill_legacy_subagent_parent_runs(store, paths)
            receipt = tracking_dir(paths) / "subagent_parent_runs_backfilled.json"
            if action == "conflicting":
                assert not receipt.exists()
                assert {path: path.read_bytes() for path in handles} == before
                return
            assert json.loads(receipt.read_text()) == {"version": 1}
            after = {path: path.read_bytes() for path in handles}
            with patch.object(
                EventJournalStore,
                "approval_continuations",
                side_effect=AssertionError("Receipt ignored"),
            ):
                await backfill_legacy_subagent_parent_runs(store, paths)
            assert {path: path.read_bytes() for path in handles} == after

        if action == "cancel":
            await cancel_approval_delegations(continuation, config=config, runtime_paths=paths, reason="Stopped")
            assert {json.loads(path.read_text())["child"]["status"] for path in handles} == {"cancelled"}
            assert report.written == []
        else:
            decisions = {call.tool_call_id: True for call in cards}
            if is_team:
                result = await resume_team(entity, paused, continuation.calls, decisions=decisions, **options)
            elif action == "unreferenced":
                assert after == before
                with pytest.raises(RuntimeError, match="Saved delegation child no longer matches its retained session"):
                    await resume(
                        approval_executor(config, paths),
                        paused,
                        cards,
                        agent_name=entity,
                        decisions=decisions,
                        **options,
                    )
                assert {path: path.read_bytes() for path in handles} == before
                assert report.written == []
                return
            else:
                result = await resume(
                    approval_executor(config, paths),
                    paused,
                    continuation.calls,
                    agent_name=entity,
                    decisions=decisions,
                    **options,
                )
            assert isinstance(result, CompletedApprovalRun)
            assert report.written == ["written"]
        assert {path: json.loads(payload) for path, payload in after.items()} == handles


@pytest.mark.asyncio
async def test_an_empty_install_records_the_receipt_without_reading_approvals(tmp_path: Path) -> None:
    """Startup without session handles never needs to page the journal."""
    paths = _runtime_paths(tmp_path)
    async with _open_journal(tmp_path / "journal.db") as store:
        with patch.object(
            EventJournalStore,
            "approval_continuations",
            side_effect=AssertionError("Unneeded journal scan"),
        ):
            await backfill_legacy_subagent_parent_runs(store, paths)
    assert json.loads((tracking_dir(paths) / "subagent_parent_runs_backfilled.json").read_text()) == {"version": 1}
