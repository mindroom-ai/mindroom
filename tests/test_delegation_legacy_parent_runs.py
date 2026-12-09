"""Startup can bind legacy pauses from primary-owned journal cards and subagent handles alone."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch, sentinel
from uuid import uuid4

import pytest

from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.plugin import PluginEntryConfig
from mindroom.constants import subagent_sessions_dir, tracking_dir
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation import legacy_parent_runs
from mindroom.delegation.legacy_parent_runs import backfill_legacy_subagent_parent_runs
from mindroom.delegation.lifecycle import start_child_turn
from mindroom.delegation.records import DelegationRecordLocator, DelegationRecordOwner
from mindroom.delegation.recovery import cancel_approval_delegations
from mindroom.delegation.sessions import load_owned_subagent_turn, reserve_subagent_turn, subagent_owner
from mindroom.delegation.state import (
    DELEGATION_STATE_KEY,
    RESTART_INTERRUPTION_REASON,
    DelegationChild,
    DelegationState,
    child_execution_identity,
)
from mindroom.delegation.storage import freeze_delegation_storage, open_child_storage
from mindroom.durable_write import write_json_file_durable
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.store import EventJournalStore
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.session_storage.store import ConversationStore, delete_runs_in_transaction
from mindroom.storage_format import check_storage_format, finalize_storage_format
from mindroom.teams import leader as team_leader
from mindroom.tool_jobs.consumption import acknowledge_saved_run
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import (
    agent_workspace_root_path,
    parse_tool_execution_identity_payload,
    serialize_tool_execution_identity,
)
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
    default_delegation_executor,
    registered_report_tool,
    respond,
    respond_team,
    resume,
    resume_team,
    strip_parent_run_binding,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.reply_span_helpers import paused_for_approval
from tests.test_delegation_audit import _child
from tests.test_delegation_execution import _child_script, _config, _leader_identity
from tests.test_plugin_lifecycle import _probe, _write

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


@asynccontextmanager
async def _open_journal(path: Path) -> AsyncIterator[EventJournalStore]:
    store = EventJournalStore.open_sqlite(path)
    try:
        yield store
    finally:
        await store.close()


@contextmanager
def _without_parent_reads(*parent_run_ids: str) -> Iterator[None]:
    get_run = ConversationStore.get_run

    def read(store: ConversationStore, run_id: str) -> AnyRunRecord | None:
        assert run_id not in parent_run_ids, f"Backfill read parent conversation run {run_id}"
        return get_run(store, run_id)

    with patch.object(ConversationStore, "get_run", autospec=True, side_effect=read):
        yield


def _assert_unbound_failure(path: Path) -> None:
    payload = json.loads(path.read_text())
    assert "parent_run_id" not in payload
    assert payload["child"]["status"] == "failed"
    assert payload["child"]["result"] == RESTART_INTERRUPTION_REASON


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
@pytest.mark.parametrize("action", ["approve", "cancel"])
async def test_startup_backfills_nested_waits_named_by_the_journal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """A nested writer's exact journaled wait stays resumable or cancellable across the upgrade."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    with registered_report_tool() as report:
        paused, child_path, grandchild_path = await _pause_with_legacy_grandchild(config, paths, monkeypatch)
        saved = json.loads(child_path.read_text())
        owner = parse_tool_execution_identity_payload(saved["owner"])
        child_run_id = saved["child"]["run_id"]
        cards = approval_calls_for(paused, default_agent="code", toolkit_names={"write_report": "report"})
        blockers: list[str] = []
        async with _open_journal(tmp_path / "journal.db") as store:
            continuation = await _save_leader_pause(store, paused, owner, cards)
            with _without_parent_reads(paused.run_id, child_run_id):
                await backfill_legacy_subagent_parent_runs(store, config, paths, blockers=blockers)
            with patch.object(
                EventJournalStore,
                "approval_continuations",
                side_effect=AssertionError("Receipt ignored"),
            ):
                await backfill_legacy_subagent_parent_runs(store, config, paths)
        assert not blockers
        assert json.loads(child_path.read_text())["parent_run_id"] == paused.run_id
        assert json.loads(grandchild_path.read_text())["parent_run_id"] == child_run_id
        if action == "cancel":
            await cancel_approval_delegations(continuation, config=config, runtime_paths=paths, reason="Stopped")
            assert all(
                json.loads(path.read_text())["child"]["status"] == "cancelled" for path in (child_path, grandchild_path)
            )
            assert not report.written
        else:
            result = await resume(
                approval_executor(config, paths),
                paused,
                cards,
                agent_name="leader",
                decisions={call.tool_call_id: True for call in cards},
                config=config,
                runtime_paths=paths,
                identity=owner,
            )
            assert isinstance(result, CompletedApprovalRun)
            assert report.written == ["written"]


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
async def test_startup_binds_a_team_sibling_paused_before_the_journal_advanced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A member's root audit can prove a later sibling whose card was never saved."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    config.agents["other"] = AgentConfig(display_name="Other")
    config.teams["squad"] = TeamConfig(
        display_name="Squad",
        role="Delegate",
        agents=["leader", "other"],
        mode="coordinate",
    )
    entity_ids(config, paths)
    identity = replace(_leader_identity(), agent_name="squad", transport_agent_name="squad")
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
    assert audit_parent != claimed.run_id
    unrelated = {}
    for agent, parent_run in (("other", audit_parent), ("leader", "unrelated-member-run")):
        owner = replace(identity, agent_name=agent)
        unrelated[await _legacy_audit_wait(config, paths, owner, parent_run)] = owner

    async with _open_journal(journal_path) as store:
        assert await store.hold_exclusively("install")
        with _without_parent_reads(claimed.run_id, audit_parent, "unrelated-member-run"):
            await backfill_legacy_subagent_parent_runs(store, config, paths)
    assert json.loads(first_path.read_text()).get("parent_run_id") == claimed.run_id
    assert json.loads(next_path.read_text()).get("parent_run_id") == claimed.run_id
    for path, owner in unrelated.items():
        _assert_unbound_failure(path)
        await _assert_no_resume_authority(path, owner, claimed.run_id, paths)
    assert (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()

    await cancel_approval_delegations(claimed, config=config, runtime_paths=paths, reason="Stopped after restart")
    assert json.loads(next_path.read_text())["child"]["status"] == "cancelled"
    assert json.loads(first_path.read_text())["child"]["status"] == "completed"


def _script_collaborate_children(monkeypatch: pytest.MonkeyPatch, *, nested: bool) -> ScriptedModel:
    code = ScriptedModel(
        _child_script(nested=False, retry=False, siblings=1) + _child_script(nested=nested, retry=False, siblings=1),
    )
    leader_saved = asyncio.Event()

    async def after_save(record: AnyRunRecord) -> None:
        await acknowledge_saved_run(record)
        if isinstance(record, RunRecord) and record.agent_id == "leader" and record.status is RunStatus.paused:
            leader_saved.set()

    # The team resumes members in stored run order; persist the leader's pause before the other member's.
    monkeypatch.setattr(team_leader, "acknowledge_saved_run", after_save)
    ScriptedAgents(
        {
            "leader": ScriptedModel([calls(tool_call("run_subagent", "first", agent_name="code", task="Report"))]),
            "other": ScriptedModel(
                [
                    [
                        Await(leader_saved.wait),
                        *calls(tool_call("run_subagent", "second", agent_name="code", task="Report")),
                    ],
                ],
            ),
            "code": code,
        },
        team=ScriptedModel([calls(tool_call("delegate_task_to_members", "members", task="Work"))]),
    ).install(monkeypatch)
    return code


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True], ids=["child", "with-descendant"])
async def test_startup_settles_another_members_child_paused_before_the_journal_advanced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    nested: bool,
) -> None:
    """A collaborate team's first card cannot prove a different member's waiting child belongs to it."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    config.agents["other"] = AgentConfig(display_name="Other", delegate_to=["code"])
    config.teams["squad"] = TeamConfig(
        display_name="Squad",
        role="Delegate",
        agents=["leader", "other"],
        mode="collaborate",
    )
    entity_ids(config, paths)
    identity = replace(_leader_identity(), agent_name="squad", transport_agent_name="squad")
    code = _script_collaborate_children(monkeypatch, nested=nested)
    journal_path = tmp_path / "journal.db"
    async with _open_journal(journal_path) as store:
        claimed, card, next_card = await _resume_sibling_before_journal_advance(store, config, paths, identity)

    root = subagent_sessions_dir(paths)
    first_id = card.tool_call_id.split(":", 1)[0]
    next_id, *descendants, _ = next_card.tool_call_id.split(":")
    assert first_id != next_id
    first_path, next_path = root / f"{first_id}.json", root / f"{next_id}.json"
    first, second = (strip_parent_run_binding(path)["child"] for path in (first_path, next_path))
    assert (first["caller_agent_name"], first["status"]) == ("leader", "completed")
    assert (second["caller_agent_name"], second["status"]) == ("other", "paused")
    records = DelegationRecordOwner(config, paths)
    first_run, second_run = (
        records.read_primary_run(DelegationRecordLocator.from_dict(child["record_locator"]))["parent_run_id"]
        for child in (first, second)
    )
    assert isinstance(first_run, str)
    assert isinstance(second_run, str)
    assert first_run
    assert second_run
    assert len({claimed.run_id, first_run, second_run}) == 3
    assert len(descendants) == int(nested)
    for descendant in descendants:
        strip_parent_run_binding(root / f"{descendant}.json")

    async with _open_journal(journal_path) as store:
        assert await store.hold_exclusively("install")
        with registered_report_tool() as report, _without_parent_reads(claimed.run_id, first_run, second_run):
            await backfill_legacy_subagent_parent_runs(store, config, paths)
            assert report.written == []
    _assert_unbound_failure(next_path)
    for descendant in descendants:
        payload = json.loads((root / f"{descendant}.json").read_text())
        assert payload["parent_run_id"] == second["run_id"]
        assert payload["child"]["status"] == "cancelled"
    assert json.loads((tracking_dir(paths) / "subagent_parent_runs_backfilled.json").read_text()) == {"version": 1}

    owner = replace(identity, agent_name="other")
    context = _delegate_runtime_context(config, paths, execution_identity=owner, agent_name="other")
    toolkit = DelegateTools(
        "other",
        paths,
        config,
        agent_workspace_root_path(paths.storage_root, "other"),
        execution_identity=owner,
        delegation_executor=default_delegation_executor(),
    )
    code.turns = [answer("Follow-up completed")]
    with registered_report_tool() as report, tool_runtime_context(replace(context, transport_agent_name="squad")):
        result = await toolkit.continue_subagent(next_id, "Try a follow-up")
        assert isinstance(result, str), result
        assert "Follow-up completed" in result
        assert report.written == []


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


async def _assert_no_resume_authority(
    path: Path,
    owner: ToolExecutionIdentity,
    run_id: str,
    runtime_paths: RuntimePaths,
) -> None:
    # Synthetic waits have no parent checkpoint to resume; check the exact handle lookup that gates resume.
    child = DelegationChild.from_dict(json.loads(path.read_text())["child"])
    assert (
        await load_owned_subagent_turn(child, owners=(owner,), parent_run_id=run_id, runtime_paths=runtime_paths)
        is None
    )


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
        wait_paths[path] = (owner, parent_run, index == 0)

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
        with _without_parent_reads(*(run_id for _, run_id, _ in wait_paths.values())):
            await backfill_legacy_subagent_parent_runs(store, config, paths)
    for path, (owner, run_id, matched) in wait_paths.items():
        if matched:
            payload = json.loads(path.read_text())
            assert payload["parent_run_id"] == run_id
            assert payload["child"]["status"] == "paused"
        else:
            _assert_unbound_failure(path)
            await _assert_no_resume_authority(path, owner, run_id, paths)


def _legacy_handle(paths: RuntimePaths, owner: ToolExecutionIdentity, child: DelegationChild) -> Path:
    path = subagent_sessions_dir(paths) / f"{child.subagent_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"owner": subagent_owner(owner), "child": asdict(child)}))
    return path


def _leader_card(owner: ToolExecutionIdentity, run_id: str, call_id: str) -> ApprovalContinuation:
    return approval_continuation(
        run_id=run_id,
        session_id=owner.session_id,
        entity_name=owner.agent_name,
        execution_identity=owner,
        room_id=owner.room_id,
        thread_id=owner.thread_id,
        requester_id=owner.requester_id,
        calls=answered_calls([call_id], approved=True),
    )


@pytest.mark.asyncio
async def test_conflicting_journal_claims_on_separate_pages_withhold_the_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Conflicting proofs cannot choose a parent, even when discovered on different journal pages."""
    paths = _runtime_paths(tmp_path)
    owner = _leader_identity()
    path = _legacy_handle(paths, owner, replace(_child(), status="paused", parent_requirement_id="wait"))
    before = path.read_bytes()
    card = _leader_card(owner, "parent-run", "child-delegation:tool")
    monkeypatch.setattr(legacy_parent_runs, "_PAGE_SIZE", 1)
    blockers: list[str] = []
    async with _open_journal(tmp_path / "journal.db") as store:
        await _save_pause(store, card)
        await _save_pause(store, replace(card, approval_id="second", run_id="other-run", response_event_id="$other"))
        await backfill_legacy_subagent_parent_runs(store, _config(paths), paths, blockers=blockers)
    assert blockers == ["subagent_parent_runs: could not verify every legacy binding"]
    assert path.read_bytes() == before
    assert not (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_on_current_card", [False, True])
async def test_journal_binding_does_not_cross_historical_or_terminal_attempts(
    tmp_path: Path,
    terminal_on_current_card: bool,
) -> None:
    """Bind the named child, but not descendants beyond a terminal child or on an earlier card."""
    paths = _runtime_paths(tmp_path)
    owner = _leader_identity()
    status = "completed" if terminal_on_current_card else "paused"
    child = replace(_child(), status=status, run_id="new-attempt", parent_requirement_id="wait")
    path = _legacy_handle(paths, owner, child)
    grandchild = replace(
        child,
        subagent_id="d" * 32,
        delegation_id="old-child",
        run_id="old-run",
        status="paused" if terminal_on_current_card else "completed",
    )
    descendant = _legacy_handle(paths, child_execution_identity(child), grandchild)
    before = descendant.read_bytes()
    nested_card = f"{child.delegation_id}:{grandchild.delegation_id}:nested-tool"
    continuation = _leader_card(owner, "current-root", nested_card)
    async with _open_journal(tmp_path / "journal.db") as store:
        await _save_pause(store, continuation)
        if not terminal_on_current_card:
            principal = store.principal(continuation.approval_id)
            claimed = await claim_continuation(principal, continuation.approval_id, runtime_generation="resume-test")
            assert claimed is not None
            current_card = f"{child.delegation_id}:tool"
            advanced = await advance_continuation(
                principal,
                claimed.approval_id,
                claimant_generation=claimed.generation,
                run_id=claimed.run_id,
                session_id=claimed.session_id,
                calls=answered_calls([current_card], approved=True),
            )
            assert advanced is not None
            activated = await principal.approvals.activate_approval_continuation(
                advanced.approval_id,
                expected_generation=advanced.generation,
            )
            assert activated is not None
            [(_, reloaded)] = await store.approval_continuations()
            assert [call.tool_call_id for call in reloaded.calls] == [current_card]
            assert [call.tool_call_id for call in reloaded.earlier_calls] == [nested_card]
        with _without_parent_reads(continuation.run_id, child.run_id):
            await backfill_legacy_subagent_parent_runs(store, _config(paths), paths)
    assert json.loads(path.read_text())["child"] == asdict(child)
    assert await load_owned_subagent_turn(
        child,
        owners=(owner,),
        parent_run_id=continuation.run_id,
        runtime_paths=paths,
    ) == (child, owner)
    if terminal_on_current_card:
        _assert_unbound_failure(descendant)
    else:
        assert descendant.read_bytes() == before
    assert (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()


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

        def fail_second(path: Path, payload: object, *, strict_atomic_replace: bool) -> None:
            if path == grandchild_path:
                msg = "Disk write failed"
                raise OSError(msg)
            write_json_file_durable(path, payload, strict_atomic_replace=strict_atomic_replace)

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


async def _pause_with_legacy_grandchild(
    config: Config,
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[PausedAttempt, Path, Path]:
    """Save an inline nested pause with no journaled approval and return its two legacy handles."""
    ScriptedAgents(
        {
            "leader": ScriptedModel(
                [
                    calls(tool_call("run_subagent", "delegate", agent_name="code", task="Report")),
                    answer("Leader done"),
                ],
            ),
            "code": ScriptedModel(_child_script(nested=True, retry=False, siblings=1)),
        },
    ).install(monkeypatch)
    paused = await respond(
        "leader",
        "Delegate",
        run_id="parent-run",
        config=config,
        runtime_paths=paths,
        identity=_leader_identity(),
    )
    assert isinstance(paused, PausedAttempt)
    [card] = approval_calls_for(paused, default_agent="code", toolkit_names={"write_report": "report"})
    child_id, grandchild_id, _ = card.tool_call_id.split(":")
    root = subagent_sessions_dir(paths)
    child_path, grandchild_path = root / f"{child_id}.json", root / f"{grandchild_id}.json"
    for path in (child_path, grandchild_path):
        assert strip_parent_run_binding(path)["child"]["status"] == "paused"
    return paused, child_path, grandchild_path


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parent_state",
    ["missing-run", "missing-descendant", "failed-on-prior-boot", "other-owner", "removed-caller"],
)
async def test_startup_settles_proven_orphan_descendants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parent_state: str,
) -> None:
    """Primary-owned proof and frozen storage survive missing runner state or a removed caller."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    with registered_report_tool() as report:
        _, child_path, grandchild_path = await _pause_with_legacy_grandchild(config, paths, monkeypatch)
        parent = json.loads(child_path.read_text())
        child = DelegationChild.from_dict(parent["child"])
        storage = open_child_storage(config, paths, child_execution_identity(child))
        if parent_state == "missing-run":
            with storage.transaction(write=True, session_id=child.session_id) as connection:
                deleted = delete_runs_in_transaction(
                    connection,
                    storage.names,
                    [child.run_id],
                    session_id=child.session_id,
                )
            assert deleted == {child.run_id}
        elif parent_state == "missing-descendant":
            assert storage.patch_run_metadata(child.session_id, child.run_id, {DELEGATION_STATE_KEY: {}})
        elif parent_state == "removed-caller":
            assert "leader" in child.storage_bindings
            del config.agents["leader"]
        else:
            grandchild = json.loads(grandchild_path.read_text())
            if parent_state == "other-owner":
                grandchild["owner"] = subagent_owner(
                    replace(child_execution_identity(child), transport_agent_name="other"),
                )
            grandchild_path.write_text(json.dumps({**grandchild, "parent_run_id": child.run_id}))
            parent["child"].update(status="failed", result=RESTART_INTERRUPTION_REASON)
            child_path.write_text(json.dumps(parent))
        before = child_path.read_bytes()
        receipt = tracking_dir(paths) / "subagent_parent_runs_backfilled.json"

        async with _open_journal(tmp_path / "journal.db") as store:
            with _without_parent_reads("parent-run"):
                if parent_state == "failed-on-prior-boot":
                    waiting = grandchild_path.read_bytes()
                    blockers: list[str] = []
                    await backfill_legacy_subagent_parent_runs(
                        store,
                        config,
                        paths,
                        blockers=blockers,
                        settle_orphans=False,
                    )
                    assert blockers == ["subagent_parent_runs: orphan settlement pending until plugins start"]
                    assert not receipt.exists()
                    assert grandchild_path.read_bytes() == waiting
                await backfill_legacy_subagent_parent_runs(store, config, paths)

        _assert_unbound_failure(child_path)
        if parent_state == "failed-on-prior-boot":
            assert child_path.read_bytes() == before
        retained = json.loads(grandchild_path.read_text())
        assert retained["parent_run_id"] == child.run_id
        if parent_state == "other-owner":
            assert retained["child"]["status"] == "paused"
        else:
            expected = "cancelled" if parent_state == "removed-caller" else "failed"
            assert retained["child"]["status"] == expected
            assert retained["child"]["result"] == RESTART_INTERRUPTION_REASON
        assert receipt.exists()
        assert report.written == []


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_blocker", [False, True])
async def test_startup_settles_orphans_after_plugin_lifespans_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prior_blocker: bool,
) -> None:
    """Settle after plugins start and stamp in the same boot, unless an earlier migration was blocked."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    with registered_report_tool() as report:
        _, child_path, grandchild_path = await _pause_with_legacy_grandchild(config, paths, monkeypatch)
        before = child_path.read_bytes()
        child = DelegationChild.from_dict(json.loads(before)["child"])
        storage = open_child_storage(config, paths, child_execution_identity(child))
        run = storage.get_run(child.run_id)
        assert run is not None
        [hook] = DelegationState.from_metadata(run.metadata).hooks.values()
        assert not hook.after_called
        probe = _probe()
        _write(
            tmp_path,
            probe,
            "recovery_probe",
            tools=f"""
import sys
from mindroom.plugin_api import hook

@hook("tool:after_call")
async def finished(ctx):
    sys.modules[{probe.__name__!r}].events.append((ctx.agent_name, ctx.tool_name, ctx.arguments["task"], str(ctx.error)))
""",
        )
        config.plugins = [PluginEntryConfig(path="./plugins/recovery_probe", required=True)]
        runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
        receipt = tracking_dir(paths) / "subagent_parent_runs_backfilled.json"
        blockers = ["another migration did not finish"] if prior_blocker else []
        initial = check_storage_format(paths)
        try:
            await runtime._bind_event_journal(blockers=blockers, initial_statuses=initial)
            [volume] = finalize_storage_format(paths, blockers=blockers, initial_statuses=initial)
            assert not volume.stamp_path.exists()
            retained = json.loads(grandchild_path.read_text())
            assert retained["parent_run_id"] == child.run_id
            assert retained["child"]["status"] == "paused"
            assert child_path.read_bytes() == before
            assert not receipt.exists()
            assert storage.get_run(child.run_id) == run
            assert probe.events == []

            await runtime.initialize(sync_mcp=False)

            assert probe.events == [
                ("start", "recovery_probe", 1, None, {}),
                ("code", "run_subagent", "Nested report", RESTART_INTERRUPTION_REASON),
            ]
            _assert_unbound_failure(child_path)
            assert json.loads(grandchild_path.read_text())["child"]["status"] == "cancelled"
            assert receipt.exists()
            assert volume.stamp_path.exists() is not prior_blocker
            assert report.written == []
        finally:
            await runtime.stop()


@pytest.mark.asyncio
async def test_corrupt_orphan_database_blocks_the_format_stamp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreadable orphan DB cannot crash startup or certify an upgrade, even on retry."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    with registered_report_tool():
        _, child_path, _ = await _pause_with_legacy_grandchild(config, paths, monkeypatch)
    before = child_path.read_bytes()
    child = DelegationChild.from_dict(json.loads(before)["child"])
    open_child_storage(config, paths, child_execution_identity(child)).path.write_bytes(b"not a sqlite database")
    receipt = tracking_dir(paths) / "subagent_parent_runs_backfilled.json"
    for _ in range(2):
        runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
        initial = check_storage_format(paths)
        blockers: list[str] = []
        try:
            await runtime._bind_event_journal(blockers=blockers, initial_statuses=initial)
            [volume] = finalize_storage_format(paths, blockers=blockers, initial_statuses=initial)
            await runtime.initialize(sync_mcp=False)
        finally:
            await runtime.stop()
        assert not volume.stamp_path.exists()
        assert not receipt.exists()
        assert child_path.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("remove_target", "frozen_target"),
    [(False, True), (True, True), (True, False)],
    ids=["configured", "removed-with-binding", "removed-without-binding"],
)
async def test_a_legacy_pause_without_a_record_does_not_block_the_receipt(
    tmp_path: Path,
    *,
    remove_target: bool,
    frozen_target: bool,
) -> None:
    """Even without an audit record, an orphan is settled without gaining resume authority."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    owner = _leader_identity()
    child = replace(
        _child(),
        child_agent_name="code",
        parent_requirement_id="wait",
        status="paused",
        execution_identity=serialize_tool_execution_identity(
            replace(owner, agent_name="code", session_id="child-session"),
        ),
        storage_bindings=freeze_delegation_storage(config, ("code",)) if frozen_target else {},
    )
    path = _legacy_handle(paths, owner, child)
    if remove_target:
        del config.agents["code"]
    unread_runs = ("parent-run", child.run_id) if remove_target and not frozen_target else ("parent-run",)
    async with _open_journal(tmp_path / "journal.db") as store:
        with _without_parent_reads(*unread_runs):
            await backfill_legacy_subagent_parent_runs(store, config, paths)
    assert (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()
    _assert_unbound_failure(path)
    await _assert_no_resume_authority(path, owner, "parent-run", paths)


@pytest.mark.asyncio
async def test_primary_orphan_handle_io_aborts_settlement(tmp_path: Path) -> None:
    """Retry primary-owned I/O failures instead of classifying them as corrupt worker storage."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    path = await _legacy_audit_wait(config, paths, _leader_identity(), "unrelated-run")
    before = path.read_bytes()
    receipt = tracking_dir(paths) / "subagent_parent_runs_backfilled.json"
    async with _open_journal(tmp_path / "journal.db") as store:
        with (
            patch(
                "mindroom.delegation.recovery.load_retained_subagent_turn",
                side_effect=PermissionError("Handle read failed"),
            ),
            pytest.raises(PermissionError, match="Handle read failed"),
        ):
            await backfill_legacy_subagent_parent_runs(store, config, paths)
        assert path.read_bytes() == before
        assert not receipt.exists()
        await backfill_legacy_subagent_parent_runs(store, config, paths)
    _assert_unbound_failure(path)
    assert receipt.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("owner", sentinel.missing, id="missing-owner"),
        pytest.param("owner", {"channel": "matrix", "agent_name": "leader", "session_id": 123}, id="malformed-owner"),
        pytest.param("owner.session_id", sentinel.missing, id="missing-owner-session-id"),
        pytest.param("owner.session_id", None, id="null-owner-session-id"),
        pytest.param("owner.session_id", "", id="empty-owner-session-id"),
        pytest.param("child.run_id", 123, id="non-string-child-run-id"),
        pytest.param("child.status", [], id="unhashable-status"),
        pytest.param("parent_run_id", "", id="empty-parent-run-id"),
        pytest.param("parent_run_id", 123, id="non-string-parent-run-id"),
    ],
)
async def test_invalid_legacy_handle_withholds_the_receipt_and_stamp(tmp_path: Path, field: str, value: object) -> None:
    """Malformed ownership data is neither an orphan to settle nor a cleanly migrated binding."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    path = await _legacy_audit_wait(config, paths, _leader_identity(), "unrelated-run")
    payload = json.loads(path.read_text())
    section, _, key = field.rpartition(".")
    target = payload[section] if section else payload
    if value is sentinel.missing:
        del target[key]
    else:
        target[key] = value
    before = json.dumps(payload).encode()
    path.write_bytes(before)
    orphan = await _legacy_audit_wait(config, paths, _leader_identity(), "another-run")
    untouched = orphan.read_bytes()

    blockers: list[str] = []
    async with _open_journal(tmp_path / "journal.db") as store:
        await backfill_legacy_subagent_parent_runs(store, config, paths, blockers=blockers)

    assert path.read_bytes() == before
    assert orphan.read_bytes() == untouched
    assert blockers == ["subagent_parent_runs: could not verify every legacy binding"]
    assert not (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()
    [volume] = finalize_storage_format(paths, blockers=blockers)
    assert volume.status != "current"
    assert not volume.stamp_path.exists()


@pytest.mark.asyncio
async def test_failed_backfill_receipt_write_withholds_the_stamp(tmp_path: Path) -> None:
    """An otherwise clean migration cannot certify the storage format without a durable receipt."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    receipt = tracking_dir(paths) / "subagent_parent_runs_backfilled.json"
    blockers: list[str] = []
    async with _open_journal(tmp_path / "journal.db") as store:
        with patch.object(legacy_parent_runs, "write_json_file_durable", side_effect=OSError("Receipt write failed")):
            assert not await backfill_legacy_subagent_parent_runs(store, config, paths, blockers=blockers)

    assert not receipt.exists()
    [volume] = finalize_storage_format(paths, blockers=blockers)
    assert volume.status != "current"
    assert not volume.stamp_path.exists()
    assert blockers == ["subagent_parent_runs: could not write backfill receipt"]


@pytest.mark.asyncio
async def test_an_empty_install_records_the_receipt_without_reading_approvals(tmp_path: Path) -> None:
    """Startup without session handles never needs to page the journal."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    blockers: list[str] = []
    async with _open_journal(tmp_path / "journal.db") as store:
        with patch.object(
            EventJournalStore,
            "approval_continuations",
            side_effect=AssertionError("Unneeded journal scan"),
        ):
            assert not await backfill_legacy_subagent_parent_runs(
                store,
                config,
                paths,
                blockers=blockers,
                settle_orphans=False,
            )
    assert json.loads((tracking_dir(paths) / "subagent_parent_runs_backfilled.json").read_text()) == {"version": 1}
    [volume] = finalize_storage_format(paths, blockers=blockers)
    assert volume.stamp_path.exists()
