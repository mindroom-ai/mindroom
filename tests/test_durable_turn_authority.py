"""Conformance at the boundaries that resume, derive from, or rerun a turn."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import fields, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock

import nio
import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import SOURCE_KIND_KEY
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.scheduler import SchedulerTools
from mindroom.custom_tools.triggers import TriggersTools
from mindroom.dispatch_source import SCHEDULED_SOURCE_KIND, TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.entity_resolution import entity_identity_registry
from mindroom.ingress_validation import IngressValidator, IngressValidatorDeps
from mindroom.message_target import MessageTarget
from mindroom.orchestration.script_checks import _ScriptCheckRunner
from mindroom.orchestration.script_runtime import _LiveScriptRuntimeResolver
from mindroom.reactive_triggers.models import (
    ReactiveTriggerRecord,
    ScriptCheckSourceSpec,
    TriggerTargetSpec,
)
from mindroom.script_runs.models import ScriptRunRecord
from mindroom.script_runs.store import ScriptRunStore
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.follow_ups import follow_up_envelope, follow_up_event
from mindroom.tool_jobs.runtime import JOB_TURN_RESTRICTIONS_KEY, BackgroundOutcome, job_visible_to_current_follow_up
from mindroom.tool_system.runtime_context import (
    ToolRuntimeContext,
    ToolRuntimeSupport,
    tool_runtime_context,
)
from mindroom.tool_system.tool_function import check_turn_restrictions
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.turn_restrictions import (
    _MALFORMED_TURN_RESTRICTIONS,
    ALL_CAPABILITIES,
    AUTOMATION_WRITE_CAPABILITY,
    SCRIPT_CHECK_WRITE_CAPABILITY,
    UNRESTRICTED,
    GitHubPRScope,
    TurnRestrictions,
    default_capability_denial_message,
)
from mindroom.workflow_runs.models import WorkflowRun
from mindroom.workflow_runs.store import WorkflowRunStore
from tests.agent_tool_helpers import toolkit_offers
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.identity_helpers import entity_ids
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    test_runtime_paths,
)
from tests.support.delivery import make_latest_thread_event_id_mock
from tests.tool_job_helpers import saved_jobs, start_job, tool_job_runtime

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore

_ROOM = "!room:example.org"
_REQUESTER = "@alice:example.org"
_THREAD = "$thread"
_PLUGIN = "plugin:charge"
_DENIALS = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, _PLUGIN}))
_SCOPED = replace(
    _DENIALS,
    github_pr_scope=GitHubPRScope("github", _REQUESTER, "coder", _ROOM, _THREAD, "1" * 64),
)
_SCRIPT_CHECK = TurnRestrictions(frozenset({SCRIPT_CHECK_WRITE_CAPABILITY}))
_LEGACY = "event_source:github:gh"


@pytest.fixture
def context(tmp_path: Path) -> ToolRuntimeContext:
    """Use a real configured room and managed identities without a running bot."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(agents={name: AgentConfig(display_name=name.title(), rooms=[_ROOM]) for name in ("coder", "planner")}),
        paths,
    )
    ids = entity_ids(config, paths)
    room = nio.MatrixRoom(_ROOM, ids["coder"].full_id)
    room.add_member(ids["planner"].full_id, "Planner", None)
    room.members_synced = True
    client = make_matrix_client_mock(user_id=ids["coder"].full_id)
    client.rooms = {_ROOM: room}
    reader = make_conversation_reader_mock()
    reader.latest_thread_event_id = make_latest_thread_event_id_mock()
    return make_test_tool_runtime_context(
        agent_name="coder",
        target=MessageTarget.resolve(_ROOM, _THREAD, "$reply"),
        requester_id=_REQUESTER,
        client=client,
        config=config,
        runtime_paths=paths,
        room=room,
        conversation_reader=reader,
        relations=make_relation_lookup(),
    )


def _follow_up_key(context: ToolRuntimeContext) -> ConversationKey:
    return ConversationKey(context.agent_name, context.room_id, context.resolved_thread_id, context.requester_id, False)


@pytest.mark.parametrize("codec", ["derived", "null", "legacy", "malformed"])
@pytest.mark.asyncio
async def test_follow_up_journal_authority(
    journal_store: EventJournalStore,
    context: ToolRuntimeContext,
    codec: str,
) -> None:
    """The job union only tightens across a journal replay, and each new follow-up is unattended."""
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
    persisted = {
        "derived": _DENIALS,
        "null": UNRESTRICTED,
        "legacy": TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY})),
        "malformed": _MALFORMED_TURN_RESTRICTIONS,
    }[codec]
    expected = TurnRestrictions.combine((persisted, _SCRIPT_CHECK))
    assert await principal.record_follow_up_turn_restrictions(event_id, envelope.origin.restrictions) == expected
    assert await principal.record_follow_up_turn_restrictions(event_id, UNRESTRICTED) == expected
    assert expected.denies(_PLUGIN) is (codec in {"derived", "malformed"})


@pytest.mark.asyncio
async def test_tool_job_authority(tmp_path: Path, context: ToolRuntimeContext) -> None:
    """A persisted job inherits arbitrary denials; visibility uses semantic rather than literal subset checks."""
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
            assert not job_visible_to_current_follow_up(denied_job)
        with tool_runtime_context(replace(context, turn_restrictions=replace(wildcard_only, no_tools=True))):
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
        ScriptRunRecord(
            run_id="run-1",
            source_digest="digest",
            grants=(),
            token_hash="digest",  # noqa: S106 - inert test value
            agent_name=context.agent_name,
            room_id=context.room_id,
            owner_user_id=context.requester_id,
            thread_root_event_id=context.resolved_thread_id,
            turn_restrictions=restrictions,
            execution_identity=serialize_tool_execution_identity(context.execution_identity),
        ),
    )
    return store


def test_script_run_authority(context: ToolRuntimeContext) -> None:
    """The real SQLite row and Matrix resolver restore the exact owner with derived denials only."""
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
        == _MALFORMED_TURN_RESTRICTIONS
    )


@pytest.mark.parametrize("field", ["room_id", "session_id", "requester_id"])
@pytest.mark.parametrize("value", [None, ""])
def test_rehydration_cannot_infer_owner(context: ToolRuntimeContext, field: str, value: str | None) -> None:
    """A missing requester must never become the transport bot's full-power identity."""
    with pytest.raises(ValueError, match="requires a room, session, and requester"):
        _support(context).context_for_identity(replace(context.execution_identity, **{field: value}))


def test_background_gateway_keeps_the_normal_worker_in_a_thread(context: ToolRuntimeContext) -> None:
    """Rebuilding a script's Matrix owner does not move calls to a reply's worker."""
    context.config.agents[context.agent_name].thread_workers = True
    paths = replace(context.runtime_paths, process_env={"MINDROOM_WORKER_BACKEND": "kubernetes"})
    context = replace(context, runtime_paths=paths)
    rebuilt = _support(context).context_for_identity(context.execution_identity)
    assert rebuilt is not None
    assert rebuilt.execution_identity == context.execution_identity
    assert context.worker_target().thread_worker_key is not None
    assert rebuilt.worker_target().thread_worker_key is None


def _workflow(context: ToolRuntimeContext, restrictions: TurnRestrictions) -> WorkflowRun:
    return WorkflowRun(
        run_id="wf-" + "a" * 32,
        agent_name=context.agent_name,
        owner_user_id=context.requester_id,
        room_id=context.room_id,
        thread_root_event_id=context.resolved_thread_id,
        execution_identity=serialize_tool_execution_identity(context.execution_identity),
        persona=None,
        title=None,
        source="def main(args): return args",
        source_digest="digest",
        args={},
        max_concurrent=1,
        max_cost_usd=None,
        resource_profile=None,
        runtime_seconds_left=None,
        origin_job_id=None,
        turn_restrictions=restrictions,
    )


def test_script_check_rebuilds_the_saved_identity(context: ToolRuntimeContext) -> None:
    """A polling rule rebinds the saved identity but cannot migrate it to another thread."""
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
    bot = SimpleNamespace(tool_runtime_support=_support(context))
    resumed = _ScriptCheckRunner._rebuild_context(rule, identity, bot, "run")
    assert isinstance(resumed, ToolRuntimeContext)
    assert resumed.execution_identity == identity
    assert resumed.correlation_id == "script-check:check:run"
    assert resumed.turn_restrictions == _SCRIPT_CHECK
    moved = replace(resumed, target=replace(resumed.target, resolved_thread_id="$other"))
    bot.tool_runtime_support = SimpleNamespace(context_for_identity=Mock(return_value=moved))
    assert _ScriptCheckRunner._rebuild_context(rule, identity, bot, "run").error_code == "identity_mismatch"


@pytest.mark.parametrize("source_kind", [SCHEDULED_SOURCE_KIND, "job_follow_up"])
@pytest.mark.asyncio
async def test_unattended_denial_survives_resume_and_matrix_relay(
    tmp_path: Path,
    context: ToolRuntimeContext,
    source_kind: str,
) -> None:
    """The recipient has no automation provenance, but still can't author a polling script."""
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
        run = _workflow(context, envelope.origin.restrictions)
        with closing(WorkflowRunStore(path)) as store:
            store.reserve_run(run)
            policy = store.get_run(run.run_id).turn_restrictions
    assert policy == _SCRIPT_CHECK

    # Stub only the transport so this relay exercises the real outbound provenance boundary.
    send = cast("AsyncMock", context.client.room_send)
    send.return_value = nio.RoomSendResponse("$relay", context.room_id)
    with tool_runtime_context(replace(context, turn_restrictions=policy)):
        sent = json.loads(
            await MatrixMessageTools().matrix_message(action="send", recipient="planner", message="Watch this"),
        )
    assert sent["status"] == "ok", sent
    content = send.await_args.kwargs["content"]
    facts = ingress.classify_source(managed_sender, {"event_id": "$relay", "content": content}, room_id=context.room_id)
    assert facts.source_kind == TRUSTED_INTERNAL_RELAY_SOURCE_KIND
    assert facts.automation_origin is None
    assert facts.restrictions == _SCRIPT_CHECK
    recipient = replace(
        context,
        agent_name="planner",
        source_kind=facts.source_kind,
        turn_restrictions=facts.restrictions,
    )
    trigger = toolkit_offers(TriggersTools(), "triggers_write")
    scheduler = toolkit_offers(SchedulerTools(), "scheduler")
    for function, action, expected in (
        (trigger, "watch_script", default_capability_denial_message(SCRIPT_CHECK_WRITE_CAPABILITY)),
        (trigger, "watch_room", None),
        (trigger, "watch_pr", None),
        (scheduler, "create", None),
    ):
        assert (
            check_turn_restrictions(
                facts.restrictions,
                function=function,
                arguments={"action": action},
                runtime_context=recipient,
            )
            == expected
        )


def test_tool_runtime_context_field_classification() -> None:
    """Adding a field requires an explicit decision about which turn boundary, if any, carries it."""
    by_kind = {
        "identity": "agent_name target requester_id",  # execution identity; reply target lives in the journal
        "live": (
            "client config runtime_paths plugins conversation_reader relations agent_reply_memberships "
            "room storage_path hooks orchestrator membership config_provider cli_approval_handler"
        ),
        "routing": "transport_agent_name persona _delegated_child fork_parent_scopes",  # identity/child routing
        "inherited": "turn_restrictions",  # only exact approval keeps the PR exception
        "provenance": (
            "correlation_id message_received_depth membership_turn_id source_kind silent hook_source "
            "turn_id parent_turn_id automation_origin"
        ),  # source journal and run/approval records
        # Interactive reply provenance is rebuilt from verified ingress, not carried by a detached identity.
        "turn_local": (
            "active_model_name attachment_ids runtime_attachment_ids runtime_media_attachments "
            "tool_function_filter tool_output_paths tool_calls_shown _resumed_team_reply _matrix_reply_available "
            "_resolved_thread_ids _memory_exposures _memory_exposure_turn_id _background_worker _interactive_reply_author"
        ),
    }
    classification = {name: kind for kind, names in by_kind.items() for name in names.split()}
    assert len(classification) == sum(len(names.split()) for names in by_kind.values())
    assert classification.keys() == {field.name for field in fields(ToolRuntimeContext)}
