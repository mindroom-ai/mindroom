"""Conformance at the boundaries that resume, derive from, or rerun a turn."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import fields, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import nio
import pytest

from mindroom.config.agent import AgentConfig
from mindroom.constants import SOURCE_KIND_KEY, TURN_RESTRICTIONS_KEY
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.scheduler import SchedulerTools
from mindroom.custom_tools.triggers import TriggersTools
from mindroom.delegation.lifecycle import running_child_run
from mindroom.dispatch_source import SCHEDULED_SOURCE_KIND, TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.entity_resolution import entity_identity_registry
from mindroom.ingress_validation import IngressValidator, IngressValidatorDeps
from mindroom.orchestration.script_checks import _ScriptCheckRunner
from mindroom.orchestration.script_runtime import _LiveScriptRuntimeResolver
from mindroom.owner_run_options import OwnerRun, OwnerRunOption, restore_owner_run
from mindroom.reactive_triggers.models import (
    ReactiveTriggerRecord,
    ScriptCheckCheckpoint,
    ScriptCheckSourceSpec,
    TriggerTargetSpec,
)
from mindroom.reply_presentation import Presentation, decode_presentation, encode_presentation
from mindroom.script_runs.store import ScriptRunStore
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.follow_ups import follow_up_envelope, follow_up_event
from mindroom.tool_jobs.runtime import JOB_TURN_RESTRICTIONS_KEY, BackgroundOutcome, job_visible_to_current_follow_up
from mindroom.tool_system.runtime_context import (
    ToolRuntimeContext,
    ToolRuntimeSupport,
    require_tool_runtime_context,
    tool_runtime_context,
)
from mindroom.tool_system.tool_function import check_turn_restrictions
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.turn_restrictions import (
    ALL_CAPABILITIES,
    AUTOMATION_WRITE_CAPABILITY,
    MALFORMED_TURN_RESTRICTIONS,
    SCRIPT_CHECK_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    UNRESTRICTED,
    GitHubPRScope,
    TurnRestrictions,
    turn_restrictions_from_trusted_content,
)
from mindroom.workflow_runs.store import WorkflowRunStore
from tests.agent_tool_helpers import toolkit_offers
from tests.conftest import delivered_matrix_side_effect, make_latest_thread_event_id_mock
from tests.delegation_helpers import ScriptedAgents
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.reply_span_helpers import paused_for_approval
from tests.test_agent_turn_runtime import _reply, _stored, _stream
from tests.test_event_journal_store import TestApprovalContinuations as _Approval
from tests.test_script_check_authoring_and_api import _call, _make_ctx
from tests.test_script_run_store import _new_run as _script
from tests.test_workflow_run_store import _run as _workflow
from tests.tool_job_helpers import saved_jobs, start_job, tool_job_runtime

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.delegation.lifecycle import ChildRunObservation
    from mindroom.event_journal import EventJournalStore

_PLUGIN = "plugin:charge"
_DENIALS = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, _PLUGIN}))
_SCOPED = replace(
    _DENIALS,
    github_pr_scope=GitHubPRScope("github", "@alice:example.org", "coder", "!room:example.org", "$thread", "1" * 64),
)
_SCRIPT_CHECK = TurnRestrictions(frozenset({SCRIPT_CHECK_WRITE_CAPABILITY}))
_LEGACY = "event_source:github:gh"


@pytest.mark.parametrize("codec", ["exact", "null", "legacy", "malformed"])
@pytest.mark.asyncio
async def test_approval_continuation_authority(journal_database: Callable[[], EventJournalStore], codec: str) -> None:
    """Only an exact same-turn pause retains the exception; null overrides legacy provenance."""
    principal = journal_database().principal("agent@alice")
    await _Approval.admit_sources(principal)
    pause = _Approval.continuation()
    scope = GitHubPRScope("gh", pause.requester_id, pause.entity_name, pause.room_id, pause.thread_id, "1" * 64)
    expected = UNRESTRICTED if codec == "null" else replace(_SCOPED, github_pr_scope=scope)
    pause = replace(pause, origin=replace(pause.origin, restrictions=expected), hook_source=_LEGACY)
    assert await paused_for_approval(principal, pause) is not None
    if codec in {"legacy", "malformed"}:
        payload = await _Approval.stored_context(principal)
        if codec == "legacy":
            del payload["origin"]["restrictions"]
            expected = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
        else:
            payload["origin"]["restrictions"] = []
            expected = MALFORMED_TURN_RESTRICTIONS
        await _Approval.store_context(principal, payload)
    restored = (
        await journal_database().principal(principal.principal_id).approvals.approval_continuation(pause.approval_id)
    )
    assert restored is not None
    assert restored.origin.restrictions == expected
    assert restored.origin.restrictions.denies(_PLUGIN) is (codec in {"exact", "malformed"})


def _follow_up_key(context: ToolRuntimeContext) -> ConversationKey:
    return ConversationKey(context.agent_name, context.room_id, context.resolved_thread_id, context.requester_id, False)


@pytest.mark.parametrize("codec", ["derived", "null", "legacy", "malformed"])
@pytest.mark.asyncio
async def test_follow_up_journal_authority(journal_store: EventJournalStore, tmp_path: Path, codec: str) -> None:
    """The job union only tightens across a journal replay, and each new follow-up is unattended."""
    context, _ = _make_ctx(tmp_path)
    key, event_id = _follow_up_key(context), "job-follow-up:1"
    event = follow_up_event(key, event_id, sender_id=context.client.user_id, now_ms=1, turn_restrictions=_SCOPED)
    assert event.source["turn_restrictions"] == _DENIALS.to_dict()
    source = dict(event.source, hook_source=_LEGACY)
    if codec == "null":
        source["turn_restrictions"] = None
    elif codec == "legacy":
        del source["turn_restrictions"]
    elif codec == "malformed":
        source["turn_restrictions"] = []
    principal = journal_store.principal("coder")
    await principal.admit(replace(event, source=source))
    envelope = follow_up_envelope(key, follow_up_id=event_id, sender_id=event.sender, prompt="Report the job.")
    expected = TurnRestrictions.combine(
        (
            _SCRIPT_CHECK,
            {
                "derived": _DENIALS,
                "null": UNRESTRICTED,
                "legacy": TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY})),
                "malformed": MALFORMED_TURN_RESTRICTIONS,
            }[codec],
        ),
    )
    assert await principal.record_follow_up_turn_restrictions(event_id, envelope.origin.restrictions) == expected
    assert await principal.record_follow_up_turn_restrictions(event_id, UNRESTRICTED) == expected
    assert expected.denies(_PLUGIN) is (codec in {"derived", "malformed"})


@pytest.mark.asyncio
async def test_tool_job_authority(tmp_path: Path) -> None:
    """A persisted job inherits arbitrary denials; visibility uses semantic rather than literal subset checks."""
    context, _ = _make_ctx(tmp_path)
    runtime = await tool_job_runtime(tmp_path)
    try:
        with tool_runtime_context(replace(context, turn_restrictions=_SCOPED)):
            await start_job(
                runtime,
                "work",
                owner=context.execution_identity,
                tool_name="plugin",
                depth=0,
                adapter={},
                operation=AsyncMock(return_value=BackgroundOutcome("completed", "done")),
            )
        job = (await saved_jobs(tmp_path))["work"]
        assert job.adapter[JOB_TURN_RESTRICTIONS_KEY] == _DENIALS.to_dict()
        denied_job = replace(job, adapter={JOB_TURN_RESTRICTIONS_KEY: []})
        context = replace(context, membership_turn_id="job-follow-up:1", turn_restrictions=_DENIALS)
        with tool_runtime_context(context):
            assert job_visible_to_current_follow_up(job)
            assert not job_visible_to_current_follow_up(denied_job)
        wildcard_only = TurnRestrictions(frozenset({ALL_CAPABILITIES}))
        with tool_runtime_context(replace(context, turn_restrictions=wildcard_only)):
            assert job_visible_to_current_follow_up(job)
            assert job_visible_to_current_follow_up(denied_job)
    finally:
        await runtime.shutdown()


def _support(context: ToolRuntimeContext) -> ToolRuntimeSupport:
    return ToolRuntimeSupport(
        runtime=SimpleNamespace(
            client=context.client,
            config=context.config,
            orchestrator=context.orchestrator,
            agent_reply_memberships=context.agent_reply_memberships,
        ),
        runtime_paths=context.runtime_paths,
        storage_path=context.runtime_paths.storage_root,
        agent_name=context.agent_name,
        matrix_id=entity_identity_registry(context.config, context.runtime_paths).current_id(context.agent_name),
        resolver=SimpleNamespace(
            deps=SimpleNamespace(conversation_reader=context.conversation_reader, relations=context.relations),
            cached_room=lambda _room_id: context.room,
        ),
        hook_context=SimpleNamespace(bindings=lambda: context.hooks),
        membership=Mock(),
    )


def _script_record(context: ToolRuntimeContext, restrictions: TurnRestrictions) -> ScriptRunStore:
    store = ScriptRunStore(context.runtime_paths)
    store.create_run(
        replace(
            _script(),
            agent_name=context.agent_name,
            room_id=context.room_id,
            owner_user_id=context.requester_id,
            thread_root_event_id=context.resolved_thread_id,
            turn_restrictions=restrictions,
            execution_identity=serialize_tool_execution_identity(context.execution_identity),
        ),
    )
    return store


def test_script_run_authority(tmp_path: Path) -> None:
    """The real SQLite row and Matrix resolver restore the exact owner with derived denials only."""
    context, _ = _make_ctx(tmp_path)
    store = _script_record(context, _SCOPED)
    bot = SimpleNamespace(running=True, tool_runtime_support=_support(context))
    resolver = _LiveScriptRuntimeResolver(context.runtime_paths, lambda _name: bot, lambda _run: None)
    run = ScriptRunStore(context.runtime_paths).get_run("run-1")
    restored = resolver.resolve(run, correlation_id="background-script:test")
    assert restored.execution_identity == context.execution_identity
    assert restored.target.reply_to_event_id is None
    assert restored.turn_restrictions == _DENIALS
    with closing(sqlite3.connect(store.database_path)) as connection, connection:
        connection.execute("UPDATE script_runs SET turn_restrictions_json = 'null'")
    assert (
        resolver.resolve(store.get_run(run.run_id), correlation_id="test").turn_restrictions
        == MALFORMED_TURN_RESTRICTIONS
    )


@pytest.mark.parametrize("field", ["room_id", "session_id", "requester_id"])
@pytest.mark.parametrize("value", [None, ""])
def test_rehydration_cannot_infer_owner(tmp_path: Path, field: str, value: str | None) -> None:
    """A missing requester must never become the transport bot's full-power identity."""
    context, _ = _make_ctx(tmp_path)
    with pytest.raises(ValueError, match="requires a room, session, and requester"):
        _support(context).context_for_identity(replace(context.execution_identity, **{field: value}))


def test_workflow_run_authority(tmp_path: Path) -> None:
    """A resumed workflow can tighten but not relax; an unreadable row never becomes unrestricted."""
    path = tmp_path / "workflows.sqlite3"
    run = _workflow(turn_restrictions=_SCOPED)
    with closing(WorkflowRunStore(path)) as store:
        store.reserve_run(run)
    with closing(WorkflowRunStore(path)) as store:
        assert store.get_run(run.run_id).turn_restrictions == _DENIALS
        tightened = store.update_run(run.run_id, run.epoch, turn_restrictions=_SCRIPT_CHECK)
        assert tightened.turn_restrictions == TurnRestrictions.combine((_DENIALS, _SCRIPT_CHECK))
        assert store.update_run(run.run_id, run.epoch, turn_restrictions=UNRESTRICTED) == tightened
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("UPDATE workflow_runs SET turn_restrictions_json = 'null'")
        assert store.get_run(run.run_id).turn_restrictions == MALFORMED_TURN_RESTRICTIONS


def test_completed_reply_authority_for_rerun() -> None:
    """A rerun reads denials, not an exception or owner option, from the old reply presentation."""
    encoded = encode_presentation(Presentation(turn_restrictions=_SCOPED))
    assert decode_presentation(encoded).turn_restrictions == _DENIALS
    assert decode_presentation(json.dumps(json.loads(encoded) | {"turn_restrictions": None})).turn_restrictions == (
        MALFORMED_TURN_RESTRICTIONS
    )


def test_script_check_rebuilds_the_saved_identity(tmp_path: Path) -> None:
    """A polling rule rebinds the saved identity but cannot migrate it to another thread."""
    context, _ = _make_ctx(tmp_path)
    identity = context.execution_identity
    source = ScriptCheckSourceSpec(agent=context.agent_name, room_id=context.room_id, source_digest="1" * 64)
    rule = ReactiveTriggerRecord(
        trigger_id="check",
        owner_user_id=context.requester_id,
        source=source,
        target=TriggerTargetSpec(agent=context.agent_name, room_id=context.room_id, prompt="Check"),
        created_at=1,
        updated_at=1,
    )
    checkpoint = ScriptCheckCheckpoint(
        source_utf8="def check(): return None",
        identity_json=serialize_tool_execution_identity(identity),
        updated_at=1,
    )
    assert _ScriptCheckRunner._parse_identity(rule, source, checkpoint) == identity
    bot = SimpleNamespace(tool_runtime_support=_support(context))
    resumed = _ScriptCheckRunner._rebuild_context(rule, identity, bot, "run")
    assert isinstance(resumed, ToolRuntimeContext)
    assert resumed.execution_identity == identity
    assert resumed.correlation_id == "script-check:check:run"
    bad_owner = _ScriptCheckRunner._parse_identity(
        rule.model_copy(update={"owner_user_id": "@other:example.org"}),
        source,
        checkpoint,
    )
    assert bad_owner.error_code == "identity_mismatch"
    bot.tool_runtime_support = SimpleNamespace(
        context_for_identity=lambda *_args, **_kw: replace(
            resumed,
            target=replace(resumed.target, resolved_thread_id="$other"),
        ),
    )
    assert _ScriptCheckRunner._rebuild_context(rule, identity, bot, "run").error_code == "identity_mismatch"


def test_trusted_matrix_null_denies_every_capability(tmp_path: Path) -> None:
    """A trusted relay naming a policy cannot erase it by writing null."""
    policy = turn_restrictions_from_trusted_content({TURN_RESTRICTIONS_KEY: None})
    assert policy.denies_all
    assert all(
        policy.denies(capability) for capability in (AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY, _PLUGIN)
    )
    context, _ = _make_ctx(tmp_path)
    verifier = Mock(return_value=None)
    plugin_tool = replace(
        toolkit_offers(SchedulerTools(), "scheduler"),
        required_capability=_PLUGIN,
        capability_verifier=verifier,
    )
    assert check_turn_restrictions(policy, function=plugin_tool, arguments={}, runtime_context=context) is not None
    verifier.assert_not_called()


@pytest.mark.parametrize("source_kind", [SCHEDULED_SOURCE_KIND, "job_follow_up"])
@pytest.mark.asyncio
async def test_unattended_denial_survives_resume_and_matrix_relay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str,
) -> None:
    """The recipient has no automation provenance, but still can't author a polling script."""
    context, _ = _make_ctx(tmp_path)
    support = _support(context)
    managed_sender = support.matrix_id.full_id
    recipient_id = entity_identity_registry(context.config, context.runtime_paths).current_id("planner")
    ingress = IngressValidator(
        IngressValidatorDeps(
            support.runtime,
            support.runtime_paths,
            "planner",
            recipient_id,
            Mock(),
            Mock(),
            AsyncMock(),
        ),
    )
    if source_kind == SCHEDULED_SOURCE_KIND:
        original = ingress.classify_source(
            managed_sender,
            {"content": {SOURCE_KIND_KEY: source_kind}},
            room_id=context.room_id,
        )
        _script_record(context, original.restrictions)
        policy = ScriptRunStore(context.runtime_paths).get_run("run-1").turn_restrictions
    else:
        envelope = follow_up_envelope(
            _follow_up_key(context),
            follow_up_id="job-follow-up:1",
            sender_id=managed_sender,
            prompt="Report",
        )
        path = tmp_path / "workflows.sqlite3"
        run = _workflow(turn_restrictions=envelope.origin.restrictions)
        with closing(WorkflowRunStore(path)) as store:
            store.reserve_run(run)
            policy = store.get_run(run.run_id).turn_restrictions
    assert policy == _SCRIPT_CHECK

    room = nio.MatrixRoom(context.room_id, managed_sender)
    room.add_member(recipient_id.full_id, "Planner", None)
    room.add_member(context.requester_id, "Owner", None)
    room.members_synced = True
    context.client.rooms = {room.room_id: room}
    context.conversation_reader.latest_thread_event_id = make_latest_thread_event_id_mock()
    send = AsyncMock(side_effect=delivered_matrix_side_effect("$relay"))
    monkeypatch.setattr("mindroom.custom_tools.matrix_conversation_operations.send_message_result", send)
    with tool_runtime_context(replace(context, room=room, orchestrator=None, turn_restrictions=policy)):
        sent = json.loads(
            await MatrixMessageTools().matrix_message(action="send", recipient="planner", message="Watch this"),
        )
    assert sent["status"] == "ok", sent
    content = send.await_args.args[2]
    facts = ingress.classify_source(managed_sender, {"event_id": "$relay", "content": content}, room_id=room.room_id)
    assert facts.source_kind == TRUSTED_INTERNAL_RELAY_SOURCE_KIND
    assert facts.automation_origin is None
    assert facts.restrictions == _SCRIPT_CHECK
    recipient = replace(
        context,
        agent_name="planner",
        room=room,
        source_kind=facts.source_kind,
        turn_restrictions=facts.restrictions,
    )
    refusal = await _call(
        TriggersTools(),
        recipient,
        action="watch_script",
        prompt="Alert",
        source="def check(): return None",
    )
    assert "not allowed from unattended automation turns" in refusal["message"]
    watch = await _call(TriggersTools(), recipient, action="watch_room", prompt="Summarize updates")
    assert watch["status"] == "ok", watch
    recipient.client.room_put_state = AsyncMock(return_value=nio.RoomPutStateResponse("$state", room.room_id))
    with tool_runtime_context(replace(recipient, orchestrator=None)):
        task = await SchedulerTools().scheduler(
            action="create",
            message="Summarize later",
            new_thread=False,
            delay_seconds=60,
        )
    assert "Summarize later" in task
    for toolkit, name, action in (
        (TriggersTools(), "triggers_write", "watch_room"),
        (TriggersTools(), "triggers_write", "watch_pr"),
        (SchedulerTools(), "scheduler", "create"),
    ):
        assert (
            check_turn_restrictions(
                facts.restrictions,
                function=toolkit_offers(toolkit, name),
                arguments={"action": action},
                runtime_context=recipient,
            )
            is None
        )


@pytest.mark.asyncio
async def test_delegated_child_does_not_inherit_its_parents_goal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A goal's child sees the inherited denials but not the parent-only tool or owner metadata."""
    child_runs: list[ChildRunObservation] = []

    async def check_child_policy() -> None:
        assert require_tool_runtime_context().turn_restrictions == _DENIALS
        observation = running_child_run()
        assert observation is not None
        child_runs.append(observation)

    reply = _reply(
        tmp_path,
        monkeypatch,
        [
            calls(tool_call("run_subagent", "delegate", agent_name="helper", task="Check the report")),
            calls(tool_call("complete_goal", "finish-goal")),
            answer("Parent done."),
        ],
        tools=("delegate",),
    )
    reply.config.agents["assistant"].delegate_to = ["helper"]
    reply.config.agents["helper"] = AgentConfig(display_name="Helper")
    entity_ids(reply.config, reply.runtime_paths)
    reply.runtime = replace(reply.runtime, turn_restrictions=_SCOPED)
    child = ScriptedModel([[Await(check_child_policy), *answer("Child done.")]])
    ScriptedAgents({"default": reply.model, "assistant": reply.model, "helper": child}).install(monkeypatch)
    chunks = await _stream(reply, prompt="Check the report", owner_run=OwnerRun(OwnerRunOption.GOAL, "$goal"))
    assert len(child_runs) == 1, chunks
    record = child_runs[0].current_record()
    assert record is not None
    assert restore_owner_run(record) is None
    assert "complete_goal" in {tool.name for tool in reply.model.requests[0].tools}
    assert "complete_goal" not in {tool.name for tool in child.requests[0].tools}
    assert restore_owner_run(_stored(reply)) == OwnerRun(OwnerRunOption.GOAL, "$goal", fulfilled=True)


def test_tool_runtime_context_field_classification() -> None:
    """Adding a field requires an explicit decision about which turn boundary, if any, carries it."""
    classification = {
        "agent_name": "identity",  # durable execution identity and reply owner
        "target": "identity",  # durable conversation/session; reply target belongs to the journal
        "requester_id": "identity",
        "client": "live",
        "config": "live",
        "runtime_paths": "live",
        "plugins": "live",
        "conversation_reader": "live",
        "relations": "live",
        "agent_reply_memberships": "live",
        "transport_agent_name": "routing",  # saved execution identity selects the serving bot
        "active_model_name": "turn_local",  # run/approval model selection
        "room": "live",
        "storage_path": "live",
        "attachment_ids": "turn_local",  # source/approval inputs; child handoffs have their own records
        "runtime_attachment_ids": "turn_local",
        "runtime_media_attachments": "turn_local",
        "hooks": "live",
        "correlation_id": "provenance",  # job source snapshot or rebuilt from the executing run
        "message_received_depth": "provenance",
        "orchestrator": "live",
        "tool_function_filter": "turn_local",
        "persona": "routing",  # durable delegation/workflow or approval owner stores its own persona
        "membership": "live",
        "membership_turn_id": "provenance",  # journal source event
        "source_kind": "provenance",
        "config_provider": "live",
        "cli_approval_handler": "live",
        "hook_source": "provenance",
        "turn_restrictions": "inherited",  # only same-turn approval retains the PR exception
        "tool_output_paths": "turn_local",
        "tool_calls_shown": "turn_local",
        "turn_id": "provenance",  # journal turn/approval and delegated run records
        "parent_turn_id": "provenance",
        "_delegated_child": "routing",
        "fork_parent_scopes": "routing",  # vetted conversation history scope
        "automation_origin": "provenance",
        "_resolved_thread_ids": "turn_local",
    }
    assert {field.name for field in fields(ToolRuntimeContext)} == classification.keys()
    assert set(classification.values()) == {"live", "identity", "inherited", "provenance", "turn_local", "routing"}
