"""Startup can bind legacy pauses from primary-owned journal cards and subagent handles alone."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.constants import subagent_sessions_dir, tracking_dir
from mindroom.delegation import legacy_parent_runs
from mindroom.delegation.legacy_parent_runs import backfill_legacy_subagent_parent_runs
from mindroom.delegation.lifecycle import start_child_turn
from mindroom.delegation.records import DelegationRecordLocator, DelegationRecordOwner
from mindroom.delegation.recovery import cancel_approval_delegations
from mindroom.delegation.sessions import reserve_subagent_turn, subagent_owner
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.store import EventJournalStore
from mindroom.history.types import HistoryScope
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.session_storage.store import ConversationStore
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from tests.approval_continuation_helpers import (
    advance_continuation,
    answered_calls,
    approval_continuation,
    claim_continuation,
    decided_calls,
)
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
    strip_parent_run_binding,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.reply_span_helpers import paused_for_approval
from tests.test_delegation_audit import _child
from tests.test_delegation_execution import _child_script, _config, _leader_identity

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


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


async def _save_leader_pause(
    store: EventJournalStore,
    paused: PausedAttempt,
    identity: ToolExecutionIdentity,
    calls: tuple[ApprovalCall, ...],
) -> ApprovalContinuation:
    return await _save_pause(
        store,
        approval_continuation(
            run_id=paused.run_id,
            session_id=paused.session_id,
            entity_name="leader",
            room_id=identity.room_id,
            thread_id=identity.thread_id,
            requester_id=identity.requester_id,
            execution_identity=identity,
            calls=calls,
        ),
    )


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
        handle_paths = list(subagent_sessions_dir(paths).glob("*.json"))
        assert len(handle_paths) == (2 if kind == "nested" else 1)
        handles = {path: strip_parent_run_binding(path) for path in handle_paths}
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
            blockers: list[str] = []
            with patch.object(
                ConversationStore,
                "get_run",
                side_effect=AssertionError("Backfill read conversation DB"),
            ):
                await backfill_legacy_subagent_parent_runs(store, config, paths, blockers=blockers)
            receipt = tracking_dir(paths) / "subagent_parent_runs_backfilled.json"
            if action == "conflicting":
                assert blockers == ["subagent_parent_runs: could not verify every legacy binding"]
                assert not receipt.exists()
                assert {path: path.read_bytes() for path in handles} == before
                return
            assert not blockers
            assert json.loads(receipt.read_text()) == {"version": 1}
            after = {path: path.read_bytes() for path in handles}
            with patch.object(
                EventJournalStore,
                "approval_continuations",
                side_effect=AssertionError("Receipt ignored"),
            ):
                await backfill_legacy_subagent_parent_runs(store, config, paths)
            assert {path: path.read_bytes() for path in handles} == after

        decisions = {call.tool_call_id: True for call in cards}
        if action == "unreferenced":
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
        if action == "cancel":
            await cancel_approval_delegations(continuation, config=config, runtime_paths=paths, reason="Stopped")
            assert {json.loads(path.read_text())["child"]["status"] for path in handles} == {"cancelled"}
            assert report.written == []
        else:
            if is_team:
                result = await resume_team(entity, paused, continuation.calls, decisions=decisions, **options)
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


async def _resume_sibling_before_journal_advance(
    store: EventJournalStore,
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> tuple[ApprovalContinuation, ApprovalCall, ApprovalCall]:
    entity = identity.agent_name
    team = config.teams.get(entity)
    members = tuple(team.agents) if team else ()
    kind = "team" if team else "agent"
    options = {"config": config, "runtime_paths": paths, "identity": identity}
    toolkit_names = {"write_report": "report"}
    with registered_report_tool() as report:
        reply = respond_team if members else respond
        first = await reply(entity, "Delegate twice", run_id="parent-run", **options)
        assert isinstance(first, PausedAttempt)
        [card] = approval_calls_for(first, default_agent="code", toolkit_names=toolkit_names)
        decisions = {card.tool_call_id: True}
        continuation = await _save_pause(
            store,
            approval_continuation(
                run_id=first.run_id,
                session_id=first.session_id,
                entity_kind=kind,
                entity_name=entity,
                team_member_names=members,
                history_scope=HistoryScope(kind=kind, scope_id=entity),
                execution_identity=identity,
                requester_id=identity.requester_id,
                room_id=identity.room_id,
                thread_id=identity.thread_id,
                calls=decided_calls((card,), decisions),
            ),
        )
        principal = store.principal(continuation.approval_id)
        claimed = await claim_continuation(principal, continuation.approval_id, runtime_generation="resume-test")
        assert claimed is not None
        if members:
            second = await resume_team(entity, first, claimed.calls, decisions=decisions, **options)
        else:
            second = await resume(
                approval_executor(config, paths),
                first,
                claimed.calls,
                agent_name=entity,
                decisions=decisions,
                **options,
            )
        assert isinstance(second, PausedAttempt)
        assert second.run_id == claimed.run_id
        assert report.written == ["written"]
    # The conversation checkpoint advanced, but the journal was left on the first card.
    assert await principal.approvals.approval_continuation(claimed.approval_id) == claimed
    [next_card] = approval_calls_for(second, default_agent="code", toolkit_names=toolkit_names)
    return claimed, card, next_card


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["agent", "team"])
async def test_startup_binds_a_sibling_paused_before_the_journal_advanced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: Literal["agent", "team"],
) -> None:
    """A root audit can prove the later sibling belongs to the run even though its card was never saved."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    entity = "squad" if kind == "team" else "leader"
    members = ("leader", "other") if kind == "team" else ()
    if members:
        config.agents["other"] = AgentConfig(display_name="Other")
        config.teams[entity] = TeamConfig(
            display_name="Squad",
            role="Delegate",
            agents=list(members),
            mode="coordinate",
        )
        entity_ids(config, paths)
    identity = replace(_leader_identity(), agent_name=entity, transport_agent_name=entity)
    ScriptedAgents(
        {
            "leader": ScriptedModel(
                [calls(tool_call("run_subagent", key, agent_name="code", task=key)) for key in ("first", "second")],
            ),
            "code": ScriptedModel(_child_script(nested=False, retry=False, siblings=2)),
        },
        team=ScriptedModel([calls(tool_call("delegate_task_to_member", "member", member_id="leader", task="Work"))]),
    ).install(monkeypatch)
    journal_path = tmp_path / "journal.db"
    async with _open_journal(journal_path) as store:
        claimed, card, next_card = await _resume_sibling_before_journal_advance(store, config, paths, identity)

    root = subagent_sessions_dir(paths)
    first_id, next_id = (call.tool_call_id.split(":", 1)[0] for call in (card, next_card))
    assert first_id != next_id
    first_path, next_path = (root / f"{subagent_id}.json" for subagent_id in (first_id, next_id))
    completed = strip_parent_run_binding(first_path)["child"]
    assert completed["status"] == "completed"
    waiting = strip_parent_run_binding(next_path)["child"]
    assert waiting["status"] == "paused"
    records = DelegationRecordOwner(config, paths)
    first_audit, next_audit = (
        records.read_primary_run(DelegationRecordLocator.from_dict(child["record_locator"]))
        for child in (completed, waiting)
    )
    audit_parent = next_audit["parent_run_id"]
    assert isinstance(audit_parent, str)
    assert audit_parent
    assert next_audit["parent_delegation_id"] is first_audit["parent_delegation_id"] is None
    assert first_audit["parent_run_id"] == audit_parent
    assert (audit_parent == claimed.run_id) is (not members)
    unrelated = {}
    if members:
        for agent, parent_run in (("other", audit_parent), ("leader", "unrelated-member-run")):
            path = await _legacy_audit_wait(config, paths, replace(identity, agent_name=agent), parent_run)
            unrelated[path] = path.read_bytes()

    async with _open_journal(journal_path) as store:
        assert await store.hold_exclusively("install")
        await backfill_legacy_subagent_parent_runs(store, config, paths)
    assert "parent_run_id" not in json.loads(first_path.read_text())
    assert json.loads(next_path.read_text()).get("parent_run_id") == claimed.run_id
    assert {path: path.read_bytes() for path in unrelated} == unrelated
    assert (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()

    await cancel_approval_delegations(claimed, config=config, runtime_paths=paths, reason="Stopped after restart")
    assert json.loads(next_path.read_text())["child"]["status"] == "cancelled"
    assert json.loads(first_path.read_text())["child"]["status"] == "completed"


async def _legacy_audit_wait(
    config: Config,
    paths: RuntimePaths,
    owner: ToolExecutionIdentity,
    parent_run: str,
) -> Path:
    child_id = uuid4().hex
    child_identity = replace(owner, agent_name="code", session_id=child_id)
    child = replace(
        _child(),
        delegation_id=child_id,
        subagent_id=child_id,
        caller_agent_name=owner.agent_name,
        child_agent_name="code",
        session_id=child_id,
        execution_identity=serialize_tool_execution_identity(child_identity),
        parent_requirement_id="wait",
        status="paused",
    )
    await start_child_turn(
        child,
        parent_run_id=parent_run,
        config=config,
        runtime_paths=paths,
        caller_execution_identity=owner,
    )
    await reserve_subagent_turn(child, owner=owner, runtime_paths=paths, parent_run_id=parent_run)
    path = subagent_sessions_dir(paths) / f"{child_id}.json"
    strip_parent_run_binding(path)
    return path


@pytest.mark.asyncio
async def test_root_audit_backfill_requires_the_exact_run_and_root_owner(tmp_path: Path) -> None:
    """Root continuations cannot vouch for team members, unrelated runs, or different owners."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    config.teams = {"squad": TeamConfig(display_name="Squad", role="Delegate", agents=["leader"], mode="coordinate")}
    entity_ids(config, paths)
    root = replace(_leader_identity(), agent_name="squad", transport_agent_name="squad")
    member = replace(root, agent_name="leader")
    agent = _leader_identity()
    continuation = approval_continuation(
        entity_kind="team",
        entity_name="squad",
        team_member_names=("leader",),
        run_id="team-run",
        session_id=root.session_id,
        room_id=root.room_id,
        thread_id=root.thread_id,
        requester_id=root.requester_id,
        execution_identity=root,
        calls=answered_calls(["other-card"], approved=True),
    )
    wait_paths = {}
    for index, (parent_run, owner) in enumerate(
        (
            ("agent-run", agent),
            ("member-run", member),
            ("team-run", member),
            ("unrelated-run", agent),
            ("agent-run", replace(agent, requester_id="@other:example.org")),
        ),
    ):
        path = await _legacy_audit_wait(config, paths, owner, parent_run)
        wait_paths[path] = "agent-run" if index == 0 else None

    async with _open_journal(tmp_path / "journal.db") as store:
        await _save_pause(store, continuation)
        await _save_pause(
            store,
            replace(
                continuation,
                approval_id="agent-approval",
                response_event_id="$agent",
                entity_kind="agent",
                entity_name="leader",
                team_member_names=(),
                run_id="agent-run",
                execution_identity=agent,
            ),
        )
        await backfill_legacy_subagent_parent_runs(store, config, paths)
    for path, expected in wait_paths.items():
        payload = json.loads(path.read_text())
        assert ("parent_run_id" in payload, payload.get("parent_run_id")) == (expected is not None, expected)


@pytest.mark.asyncio
async def test_backfill_does_not_bind_a_completed_grandchild_to_its_parents_new_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prior generation's completed grandchild belongs to the attempt before its parent switched models."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths, child_tools=("report", "thread_model"))
    config.models["alternate"] = config.models["default"].model_copy(update={"id": "alternate-model"})
    identity = replace(_leader_identity(), transport_agent_name="leader")
    ScriptedAgents(
        {
            "leader": ScriptedModel([calls(tool_call("run_subagent", "delegate", agent_name="code", task="Report"))]),
            "code": ScriptedModel(
                [
                    calls(tool_call("run_subagent", "nested", agent_name="code", task="Nested report")),
                    calls(tool_call("write_report", "nested-report")),
                    answer("Grandchild done"),
                    calls(
                        tool_call(
                            "thread_model",
                            "switch",
                            action="switch",
                            model_name="alternate",
                            when="after-toolcall",
                        ),
                    ),
                    calls(tool_call("write_report", "second-report")),
                ],
            ),
        },
    ).install(monkeypatch)
    options = {"config": config, "runtime_paths": paths, "identity": identity}
    toolkit_names = {"write_report": "report"}
    root = subagent_sessions_dir(paths)
    journal_path = tmp_path / "journal.db"
    async with _open_journal(journal_path) as store:
        with registered_report_tool():
            first = await respond("leader", "Delegate", run_id="parent-run", **options)
            assert isinstance(first, PausedAttempt)
            [first_card] = approval_calls_for(first, default_agent="code", toolkit_names=toolkit_names)
            child_id, grandchild_id, _ = first_card.tool_call_id.split(":")
            child_path, grandchild_path = root / f"{child_id}.json", root / f"{grandchild_id}.json"
            first_attempt = json.loads(child_path.read_text())["child"]["run_id"]
            decisions = {first_card.tool_call_id: True}
            first_generation = await _save_leader_pause(
                store,
                first,
                identity,
                decided_calls((first_card,), decisions),
            )
            principal = store.principal(first_generation.approval_id)
            claimed = await claim_continuation(
                principal,
                first_generation.approval_id,
                runtime_generation="resume-test",
            )
            assert claimed is not None
            second = await resume(
                approval_executor(config, paths),
                first,
                claimed.calls,
                agent_name="leader",
                decisions=decisions,
                **options,
            )
            assert isinstance(second, PausedAttempt)
        next_cards = approval_calls_for(second, default_agent="code", toolkit_names=toolkit_names)
        generation = await advance_continuation(
            principal,
            claimed.approval_id,
            claimant_generation=claimed.generation,
            run_id=second.run_id,
            session_id=second.session_id,
            calls=next_cards,
        )
        assert generation is not None
        assert generation.generation == 1
        assert generation.earlier_calls == claimed.calls
        assert [card.tool_call_id for card in generation.calls] == [f"{child_id}:second-report"]

    child, grandchild = (strip_parent_run_binding(path) for path in (child_path, grandchild_path))
    assert child["child"]["status"] == "paused"
    assert child["child"]["run_id"] != first_attempt
    assert child["child"]["model_name"] == "alternate"
    assert grandchild["child"]["status"] == "completed"
    assert grandchild["parent_run_id"] == first_attempt
    assert child["parent_run_id"] == generation.run_id
    before = grandchild_path.read_bytes()

    async with _open_journal(journal_path) as store:
        assert await store.hold_exclusively("install")
        await backfill_legacy_subagent_parent_runs(store, config, paths)

    assert json.loads(child_path.read_text()) == child
    assert grandchild_path.read_bytes() == before


@pytest.mark.asyncio
async def test_failed_binding_write_aborts_startup_with_ready_approval_intact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a partial write, a new startup can bind the remaining child and resume the same ready approval."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    identity = replace(_leader_identity(), transport_agent_name="leader")
    ScriptedAgents(
        {
            "leader": ScriptedModel(
                [calls(tool_call("run_subagent", "delegate", agent_name="code", task="Report")), answer("Leader done")],
            ),
            "code": ScriptedModel(_child_script(nested=True, retry=False, siblings=1)),
        },
    ).install(monkeypatch)
    journal_path = tmp_path / "journal.db"
    options = {"config": config, "runtime_paths": paths, "identity": identity}
    with registered_report_tool() as report:
        paused = await respond("leader", "Delegate", run_id="parent-run", **options)
        assert isinstance(paused, PausedAttempt)
        [card] = approval_calls_for(paused, default_agent="code", toolkit_names={"write_report": "report"})
        child_id, grandchild_id, _ = card.tool_call_id.split(":")
        child_path, grandchild_path = (
            subagent_sessions_dir(paths) / f"{sid}.json" for sid in (child_id, grandchild_id)
        )
        for path in (child_path, grandchild_path):
            strip_parent_run_binding(path)
        decisions = {card.tool_call_id: True}
        async with _open_journal(journal_path) as store:
            ready = await _save_leader_pause(store, paused, identity, decided_calls((card,), decisions))
            assert ready.state == "ready"

        durable_write = legacy_parent_runs.write_json_file_durable

        def fail_second(path: Path, payload: object, *, strict_atomic_replace: bool) -> None:
            if path == grandchild_path:
                msg = "Disk write failed"
                raise OSError(msg)
            durable_write(path, payload, strict_atomic_replace=strict_atomic_replace)

        async with _open_journal(journal_path) as store:
            runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
            with (
                patch.object(runtime, "event_journal_store", return_value=store),
                patch("mindroom.orchestrator.bind_event_journal", new=AsyncMock(return_value="install")),
                patch.object(EventJournalStore, "load_approval_signals", new_callable=AsyncMock) as load_signals,
                patch.object(legacy_parent_runs, "write_json_file_durable", side_effect=fail_second),
                pytest.raises(OSError, match="Disk write failed"),
            ):
                await runtime._bind_event_journal()
            load_signals.assert_not_awaited()
            assert await store.principal(ready.approval_id).approvals.approval_continuation(ready.approval_id) == ready
        bound_child = child_path.read_bytes()
        assert json.loads(bound_child)["parent_run_id"] == paused.run_id
        assert "parent_run_id" not in json.loads(grandchild_path.read_text())
        assert not (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()

        async with _open_journal(journal_path) as store:
            runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
            with (
                patch.object(runtime, "event_journal_store", return_value=store),
                patch("mindroom.orchestrator.bind_event_journal", new=AsyncMock(return_value="install")),
            ):
                await runtime._bind_event_journal()
            assert child_path.read_bytes() == bound_child
            assert (
                json.loads(grandchild_path.read_text())["parent_run_id"] == json.loads(bound_child)["child"]["run_id"]
            )
            claimed = await claim_continuation(
                store.principal(ready.approval_id),
                ready.approval_id,
                runtime_generation="retry",
            )
            assert claimed is not None
        resumed = await resume(
            approval_executor(config, paths),
            paused,
            claimed.calls,
            agent_name="leader",
            decisions=decisions,
            **options,
        )
        assert isinstance(resumed, CompletedApprovalRun)
        assert report.written == ["written"]


@pytest.mark.asyncio
async def test_a_legacy_pause_without_a_record_does_not_block_the_receipt(tmp_path: Path) -> None:
    """A pre-record wait has no audit claim and is left alone, not treated as malformed."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    child = replace(_child(), parent_requirement_id="wait", status="paused", record_locator={})
    path = subagent_sessions_dir(paths) / f"{child.subagent_id}.json"
    path.parent.mkdir(parents=True)
    legacy = json.dumps({"owner": subagent_owner(_leader_identity()), "child": asdict(child)})
    path.write_text(legacy)

    blockers: list[str] = []
    async with _open_journal(tmp_path / "journal.db") as store:
        await backfill_legacy_subagent_parent_runs(store, config, paths, blockers=blockers)

    assert not blockers
    assert (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()
    assert path.read_text() == legacy


@pytest.mark.asyncio
async def test_a_legacy_pause_with_unhashable_status_withholds_the_receipt(tmp_path: Path) -> None:
    """A malformed child snapshot is left alone without stopping startup."""
    paths = _runtime_paths(tmp_path)
    child = replace(_child(), parent_requirement_id="wait")
    path = subagent_sessions_dir(paths) / f"{child.subagent_id}.json"
    path.parent.mkdir(parents=True)
    legacy = json.dumps({"owner": subagent_owner(_leader_identity()), "child": {**asdict(child), "status": []}})
    path.write_text(legacy)

    blockers: list[str] = []
    async with _open_journal(tmp_path / "journal.db") as store:
        await backfill_legacy_subagent_parent_runs(store, _config(paths), paths, blockers=blockers)

    assert blockers == ["subagent_parent_runs: could not verify every legacy binding"]
    assert not (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()
    assert path.read_text() == legacy


@pytest.mark.asyncio
async def test_an_empty_install_records_the_receipt_without_reading_approvals(tmp_path: Path) -> None:
    """Startup without session handles never needs to page the journal."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    async with _open_journal(tmp_path / "journal.db") as store:
        with patch.object(
            EventJournalStore,
            "approval_continuations",
            side_effect=AssertionError("Unneeded journal scan"),
        ):
            await backfill_legacy_subagent_parent_runs(store, config, paths)
    assert json.loads((tracking_dir(paths) / "subagent_parent_runs_backfilled.json").read_text()) == {"version": 1}
