"""Startup can bind legacy pauses from primary-owned journal cards and subagent handles alone."""

from __future__ import annotations

import asyncio
import errno
import json
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal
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
from mindroom.delegation.storage import open_child_storage
from mindroom.durable_write import write_json_file_durable
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.store import EventJournalStore
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.session_storage.schema import quote_identifier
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
    from os import stat_result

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
            with _without_parent_reads(paused.run_id, "unrelated-run"):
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
            for path in handles:
                _assert_unbound_failure(path)
            with pytest.raises(RuntimeError, match="Saved delegation child no longer matches its retained session"):
                await resume(
                    approval_executor(config, paths),
                    paused,
                    cards,
                    agent_name=entity,
                    decisions=decisions,
                    **options,
                )
            assert {path: path.read_bytes() for path in handles} == after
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
            owner = replace(identity, agent_name=agent)
            path = await _legacy_audit_wait(config, paths, owner, parent_run)
            unrelated[path] = owner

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
) -> tuple[Path, Path]:
    """Save an inline nested pause with no journaled approval and return its two legacy handles."""
    ScriptedAgents(
        {
            "leader": ScriptedModel([calls(tool_call("run_subagent", "delegate", agent_name="code", task="Report"))]),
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
    return child_path, grandchild_path


@pytest.mark.asyncio
async def test_startup_binds_a_terminal_child_named_by_a_journal_card(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The terminal outcome still belongs to the waiting parent, but cannot bind deeper waits."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    with registered_report_tool():
        child_path, grandchild_path = await _pause_with_legacy_grandchild(config, paths, monkeypatch)
    terminal = json.loads(child_path.read_text())
    terminal["child"].update(status="completed", result="Child finished before restart")
    child_path.write_text(json.dumps(terminal))
    child = DelegationChild.from_dict(terminal["child"])
    owner = parse_tool_execution_identity_payload(terminal["owner"])
    parent_run_id = "parent-run"
    continuation = approval_continuation(
        run_id=parent_run_id,
        session_id=owner.session_id,
        entity_name=owner.agent_name,
        execution_identity=owner,
        room_id=owner.room_id,
        thread_id=owner.thread_id,
        requester_id=owner.requester_id,
        calls=answered_calls([f"{child.delegation_id}:{grandchild_path.stem}:write-report"], approved=True),
    )
    blockers: list[str] = []
    async with _open_journal(tmp_path / "journal.db") as store:
        await _save_pause(store, continuation)
        with _without_parent_reads(parent_run_id, child.run_id):
            await backfill_legacy_subagent_parent_runs(store, config, paths, blockers=blockers)

    assert json.loads(child_path.read_text()) == {**terminal, "parent_run_id": parent_run_id}
    assert await load_owned_subagent_turn(child, owners=(owner,), parent_run_id=parent_run_id, runtime_paths=paths) == (
        child,
        owner,
    )
    _assert_unbound_failure(grandchild_path)
    assert not blockers
    assert (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()


@pytest.mark.asyncio
async def test_startup_cancels_an_orphans_grandchild_when_its_caller_was_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A removed caller's orphan still has frozen storage for recovering its paused descendant."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    with registered_report_tool() as report:
        child_path, grandchild_path = await _pause_with_legacy_grandchild(config, paths, monkeypatch)
        child = json.loads(child_path.read_text())["child"]
        assert "leader" in child["storage_bindings"]
        del config.agents["leader"]

        async with _open_journal(tmp_path / "journal.db") as store:
            with _without_parent_reads("parent-run"):
                await backfill_legacy_subagent_parent_runs(store, config, paths)

        _assert_unbound_failure(child_path)
        retained = json.loads(grandchild_path.read_text())
        assert retained["parent_run_id"] == child["run_id"]
        assert retained["child"]["status"] == "cancelled"
        assert retained["child"]["result"] == RESTART_INTERRUPTION_REASON
        assert (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()
        assert report.written == []


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_state", ["missing-run", "missing-descendant", "failed-on-prior-boot", "other-owner"])
async def test_startup_settles_proven_descendants_without_the_parents_runner_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parent_state: str,
) -> None:
    """Primary-owned handles and audits can prove a wait abandoned even if the parent cannot cascade to it."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    with registered_report_tool() as report:
        child_path, grandchild_path = await _pause_with_legacy_grandchild(config, paths, monkeypatch)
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
            assert retained["child"]["status"] == "failed"
            assert retained["child"]["result"] == RESTART_INTERRUPTION_REASON
        assert receipt.exists()
        assert report.written == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malformed",
    [
        *(
            pytest.param({name: None}, id=f"null-{name}")
            for name in ("children", "gates", "hooks", "pending_tools", "pending_tool_sources", "storage_bindings")
        ),
        pytest.param({"children": [[]]}, id="non-object-child"),
        pytest.param({"hooks": {"wait": None}}, id="non-object-hook"),
        pytest.param({"pending_tool_sources": {"card": None}}, id="non-object-source"),
    ],
)
async def test_malformed_orphan_runner_metadata_withholds_the_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    malformed: dict[str, object],
) -> None:
    """A structurally corrupt runner row leaves the orphan untouched rather than crashing every boot."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    with registered_report_tool():
        child_path, _ = await _pause_with_legacy_grandchild(config, paths, monkeypatch)
    before = child_path.read_bytes()
    child = DelegationChild.from_dict(json.loads(before)["child"])
    storage = open_child_storage(config, paths, child_execution_identity(child))
    assert storage.patch_run_metadata(child.session_id, child.run_id, {DELEGATION_STATE_KEY: malformed})
    blockers: list[str] = []

    async with _open_journal(tmp_path / "journal.db") as store:
        await backfill_legacy_subagent_parent_runs(store, config, paths, blockers=blockers)

    assert blockers == ["subagent_parent_runs: could not verify every legacy binding"]
    assert child_path.read_bytes() == before
    assert not (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()


@pytest.mark.asyncio
async def test_startup_settles_orphans_after_plugin_lifespans_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Binding alone leaves a legacy orphan paused; initialize emits its descendant's terminal hook once."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    with registered_report_tool() as report:
        child_path, grandchild_path = await _pause_with_legacy_grandchild(config, paths, monkeypatch)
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
        blockers: list[str] = []
        try:
            await runtime._bind_event_journal(blockers=blockers)
            retained = json.loads(grandchild_path.read_text())
            assert retained["parent_run_id"] == child.run_id
            assert retained["child"]["status"] == "paused"
            assert blockers == ["subagent_parent_runs: orphan settlement pending until plugins start"]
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
            assert report.written == []
        finally:
            await runtime.stop()


def _damage_orphan_storage(
    child_path: Path,
    config: Config,
    paths: RuntimePaths,
    case: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = DelegationChild.from_dict(json.loads(child_path.read_text())["child"])
    storage = open_child_storage(config, paths, child_execution_identity(child))
    if case == "corrupt-sqlite-db":
        assert storage.path.is_file()
        storage.path.write_bytes(b"not a sqlite database")
    elif case == "unsearchable-sessions":
        lstat = Path.lstat

        def deny_database_stat(path: Path) -> stat_result:
            # Deny lookup below sessions/ even when the tests run as root.
            if path == storage.path:
                raise PermissionError(errno.EACCES, "Cannot search child sessions directory", path)
            return lstat(path)

        monkeypatch.setattr(Path, "lstat", deny_database_stat)
    else:
        if case == "non-object-tool-row":
            table = quote_identifier(storage.names.log_tools)
            query = f"UPDATE {table} SET data = ? WHERE run_id = ? AND ord = 0"  # noqa: S608
        else:
            table = quote_identifier(storage.names.log_runs)
            query = f"UPDATE {table} SET metadata = ? WHERE run_id = ?"  # noqa: S608
        with storage.transaction(write=True, session_id=child.session_id) as connection:
            cursor = connection.execute(query, ('["bad"]', child.run_id))
            assert cursor.rowcount == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "no-orphan",
        "clean-orphan",
        "clean-orphan-with-prior-blocker",
        "non-object-metadata",
        "non-object-tool-row",
        "corrupt-sqlite-db",
        "unsearchable-sessions",
    ],
)
async def test_storage_format_stamp_waits_for_legacy_orphan_settlement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Stamp on the same boot once all migrations, including any deferred orphan settlement, succeed."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    receipt = tracking_dir(paths) / "subagent_parent_runs_backfilled.json"
    unreadable = case in {"non-object-metadata", "non-object-tool-row", "corrupt-sqlite-db", "unsearchable-sessions"}
    prior_blockers = ["another startup migration did not finish"] if case == "clean-orphan-with-prior-blocker" else []
    child_path = None
    if case != "no-orphan":
        with registered_report_tool():
            child_path, _ = await _pause_with_legacy_grandchild(config, paths, monkeypatch)
        if unreadable:
            _damage_orphan_storage(child_path, config, paths, case, monkeypatch)

    async def boot() -> None:
        initial = check_storage_format(paths)
        blockers = prior_blockers.copy()
        runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
        try:
            await runtime._bind_event_journal(blockers=blockers, initial_statuses=initial)
            [volume] = finalize_storage_format(paths, blockers=blockers, initial_statuses=initial)
            assert (volume.status == "current") == (child_path is None)
            assert volume.stamp_path.exists() == (child_path is None)
            assert receipt.exists() == (child_path is None)

            with patch("mindroom.orchestrator.finalize_storage_format", wraps=finalize_storage_format) as finalize:
                await runtime.initialize(sync_mcp=False)

            [volume] = check_storage_format(paths)
            should_stamp = not unreadable and not prior_blockers
            assert (volume.status == "current") == should_stamp
            assert volume.stamp_path.exists() == should_stamp
            assert receipt.exists() == (not unreadable)
            assert finalize.call_count == int(child_path is not None)
        finally:
            await runtime.stop()
        if child_path is not None:
            if unreadable:
                assert json.loads(child_path.read_text())["child"]["status"] == "paused"
            else:
                _assert_unbound_failure(child_path)

    await boot()
    if unreadable:
        await boot()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("remove_target", "frozen_target"),
    [(False, True), (True, True), (True, False)],
    ids=["configured", "removed-with-binding", "removed-without-binding"],
)
async def test_a_legacy_pause_without_a_record_does_not_block_the_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    remove_target: bool,
    frozen_target: bool,
) -> None:
    """A pre-record wait is settled without a parent binding, even after its target is removed."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    options = {"config": config, "runtime_paths": paths, "identity": _leader_identity()}
    ScriptedAgents(
        {
            "leader": ScriptedModel([calls(tool_call("run_subagent", "delegate", agent_name="code", task="Report"))]),
            "code": ScriptedModel(_child_script(nested=False, retry=False, siblings=1)),
        },
    ).install(monkeypatch)
    with registered_report_tool() as report:
        paused = await respond("leader", "Delegate", run_id="parent-run", **options)
        assert isinstance(paused, PausedAttempt)
        [path] = subagent_sessions_dir(paths).glob("*.json")
        legacy = strip_parent_run_binding(path)
        del legacy["parent_run_id"]
        legacy["child"]["record_locator"] = {}
        if not frozen_target:
            del legacy["child"]["storage_bindings"]["code"]
        path.write_text(json.dumps(legacy))
        boot_config = (
            config.model_copy(update={"agents": {"leader": config.agents["leader"]}}) if remove_target else config
        )
        blockers: list[str] = []
        unread_runs = [paused.run_id]
        if remove_target and not frozen_target:
            unread_runs.append(legacy["child"]["run_id"])
        async with _open_journal(tmp_path / "journal.db") as store:
            with _without_parent_reads(*unread_runs):
                await backfill_legacy_subagent_parent_runs(store, boot_config, paths, blockers=blockers)

        assert not blockers
        assert (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()
        _assert_unbound_failure(path)
        cards = approval_calls_for(paused, default_agent="code", toolkit_names={"write_report": "report"})
        with pytest.raises(RuntimeError, match="Saved delegation child no longer matches its retained session"):
            await resume(
                approval_executor(config, paths),
                paused,
                cards,
                agent_name="leader",
                decisions={call.tool_call_id: True for call in cards},
                **options,
            )
        assert report.written == []


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ValueError, OSError])
async def test_startup_orphan_settlement_error_withholds_the_receipt(tmp_path: Path, error: type[Exception]) -> None:
    """Malformed handles withhold the receipt; primary-owned session I/O errors abort startup for retry."""
    paths = _runtime_paths(tmp_path)
    config = _config(paths)
    path = await _legacy_audit_wait(config, paths, _leader_identity(), "unrelated-run")
    before = path.read_bytes()
    receipt = tracking_dir(paths) / "subagent_parent_runs_backfilled.json"
    blockers: list[str] = []
    async with _open_journal(tmp_path / "journal.db") as store:
        with patch(
            "mindroom.delegation.recovery.load_retained_subagent_turn",
            side_effect=error("Retained subagent session read failed"),
        ):
            if error is OSError:
                with pytest.raises(OSError, match="Retained subagent session read failed"):
                    await backfill_legacy_subagent_parent_runs(store, config, paths, blockers=blockers)
                assert not blockers
            else:
                await backfill_legacy_subagent_parent_runs(store, config, paths, blockers=blockers)
                assert blockers == ["subagent_parent_runs: could not verify every legacy binding"]
        assert path.read_bytes() == before
        assert not receipt.exists()
        await backfill_legacy_subagent_parent_runs(store, config, paths)
    _assert_unbound_failure(path)
    assert receipt.exists()


@pytest.mark.asyncio
async def test_a_legacy_pause_with_unhashable_status_withholds_the_receipt(tmp_path: Path) -> None:
    """A malformed child snapshot is left alone without stopping startup."""
    paths = _runtime_paths(tmp_path)
    child = replace(_child(), parent_requirement_id="wait")
    path = subagent_sessions_dir(paths) / f"{child.subagent_id}.json"
    path.parent.mkdir(parents=True)
    legacy = json.dumps({"owner": subagent_owner(_leader_identity()), "child": {**asdict(child), "status": []}})
    path.write_text(legacy)
    config = _config(paths)
    orphan_path = await _legacy_audit_wait(config, paths, _leader_identity(), "unrelated-run")
    before = orphan_path.read_bytes()

    blockers: list[str] = []
    async with _open_journal(tmp_path / "journal.db") as store:
        await backfill_legacy_subagent_parent_runs(store, config, paths, blockers=blockers, settle_orphans=False)

    assert blockers == ["subagent_parent_runs: could not verify every legacy binding"]
    assert not (tracking_dir(paths) / "subagent_parent_runs_backfilled.json").exists()
    assert path.read_text() == legacy
    assert orphan_path.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("owner", sentinel.missing, id="missing-owner"),
        pytest.param("owner", {"channel": "matrix", "agent_name": "leader", "session_id": 123}, id="malformed-owner"),
        pytest.param("owner.session_id", sentinel.missing, id="missing-owner-session-id"),
        pytest.param("owner.session_id", None, id="null-owner-session-id"),
        pytest.param("owner.session_id", "", id="empty-owner-session-id"),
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

    blockers: list[str] = []
    async with _open_journal(tmp_path / "journal.db") as store:
        await backfill_legacy_subagent_parent_runs(store, config, paths, blockers=blockers)

    assert path.read_bytes() == before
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
    async with _open_journal(tmp_path / "journal.db") as store:
        with patch.object(
            EventJournalStore,
            "approval_continuations",
            side_effect=AssertionError("Unneeded journal scan"),
        ):
            await backfill_legacy_subagent_parent_runs(store, config, paths, settle_orphans=False)
    assert json.loads((tracking_dir(paths) / "subagent_parent_runs_backfilled.json").read_text()) == {"version": 1}
