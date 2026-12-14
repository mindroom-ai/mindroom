"""Tests for io.mindroom.suppress_push propagation, working-state checks, delivery, and agent handoffs."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, patch

import nio
import pytest

from mindroom.attachments.storage import register_local_attachment
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import SKIP_MENTIONS_KEY
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.delegation.lifecycle import NodeAdmission
from mindroom.delivery_gateway import DeliveryGateway, DeliveryGatewayDeps, ResponseIdentity
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.matrix.client_delivery import build_edit_event_content
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.encrypted_event_metadata import encryption_visible_metadata
from mindroom.matrix.large_messages import prepare_large_message
from mindroom.matrix_content_keys import (
    SILENT_SCHEDULE_CLEARTEXT_KEY,
    SILENT_SCHEDULE_RUN_EVENT_TYPE,
    STREAM_STATUS_KEY,
    SUPPRESS_PUSH_KEY,
)
from mindroom.message_target import MessageTarget
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_sources import ResponseSources
from mindroom.response_turn import publish_error_run_metadata
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.follow_ups import (
    _FOLLOW_UP_LIMIT,
    _follow_up_event_id,
    _has_working_jobs_for_conversation,
    follow_up_envelope,
    follow_up_event,
    has_working_jobs_for_reply,
    next_follow_up_id,
)
from mindroom.tool_jobs.instances import pin_background_tool_jobs
from mindroom.tool_jobs.runtime import BackgroundOutcome, JobSpec, register_background_runtime
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.events import FailedReply
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.workflow_runs.agent_nodes import AgentRuntime, launch_child
from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun, new_workflow_run_id
from mindroom.workflow_runs.store import WorkflowRunStore
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.bot_helpers import unique_room_send_responses
from tests.identity_helpers import entity_ids
from tests.response_runner_helpers import _bot, _envelope, _noop_typing, _target
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    test_runtime_paths,
)
from tests.support.delivery import (
    delivered_matrix_side_effect,
    make_latest_thread_event_id_mock,
    patch_send_file_outcome,
)
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import message_origin
from tests.support.turn_mocks import patch_response_runner_module
from tests.tool_job_helpers import awaiting_approval, job_owner, start_job, tool_job_runtime, wait_for_status

if TYPE_CHECKING:
    from mindroom.workflow_runs.engine import WorkflowEngine

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.delegation.state import DelegationChild
    from mindroom.response_turn import ResponseTurnContext, TurnSinks
    from mindroom.tool_jobs.runtime import ToolJobRuntime
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


class _UploadClient:
    user_id = "@mindroom_general:example.com"
    device_id = "DEVICE"
    olm = None

    def __init__(self, uri: str) -> None:
        self._uri = uri

    async def upload(self, *_args: object, **_kwargs: object) -> tuple[nio.UploadResponse, None]:
        return nio.UploadResponse(self._uri), None


def _conversation_key(owner: ToolExecutionIdentity, *, silent: bool = False) -> ConversationKey:
    assert owner.room_id is not None
    assert owner.requester_id is not None
    return ConversationKey(
        recipient=owner.recipient,
        room_id=owner.room_id,
        thread_id=owner.resolved_thread_id,
        requester_id=owner.requester_id,
        silent=silent,
    )


def _runner_key(bot: AgentBot) -> ConversationKey:
    return ConversationKey(
        recipient=bot.agent_name,
        room_id="!room:localhost",
        thread_id="$thread",
        requester_id="@alice:example.com",
        silent=False,
    )


def _runner_owner(key: ConversationKey) -> ToolExecutionIdentity:
    return replace(
        job_owner(),
        agent_name=key.recipient,
        requester_id=key.requester_id,
        room_id=key.room_id,
        thread_id=key.thread_id,
        resolved_thread_id=key.thread_id,
    )


async def _runner_runtime(bot: AgentBot, tmp_path: Path) -> ToolJobRuntime:
    runtime = await tool_job_runtime(tmp_path)
    pin_background_tool_jobs(bot.config, bot.runtime_paths)
    register_background_runtime(bot.runtime_paths, runtime)
    return runtime


async def _start_forever(
    runtime: ToolJobRuntime,
    job_id: str,
    owner: ToolExecutionIdentity,
    *,
    kind: str = "tool",
    adapter: dict[str, Any] | None = None,
    source_kind: str = "message",
) -> None:
    async def forever() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    await start_job(
        runtime,
        job_id,
        tool_name="work",
        kind=kind,
        depth=0,
        adapter=adapter or {},
        owner=owner,
        operation=forever,
        source_kind=source_kind,
    )


async def _start_awaiting_approval(
    runtime: ToolJobRuntime,
    job_id: str,
    owner: ToolExecutionIdentity,
    *,
    kind: str = "tool",
    adapter: dict[str, Any] | None = None,
) -> None:
    await start_job(
        runtime,
        job_id,
        tool_name="approve_me",
        kind=kind,
        depth=0,
        adapter=adapter or {},
        owner=owner,
        operation=partial(awaiting_approval, runtime, job_id),
    )
    await wait_for_status(runtime, job_id, "awaiting_approval")


async def _start_ended(
    runtime: ToolJobRuntime,
    job_id: str,
    outcome: BackgroundOutcome,
    owner: ToolExecutionIdentity,
    *,
    source_event_id: str | None = "$msg",
    source_kind: str = "message",
    adapter: dict[str, Any] | None = None,
) -> None:
    async def finish() -> BackgroundOutcome:
        return outcome

    await start_job(
        runtime,
        job_id,
        tool_name="work",
        depth=0,
        adapter=adapter or {},
        owner=owner,
        operation=finish,
        source_event_id=source_event_id,
        source_kind=source_kind,
    )
    await wait_for_status(runtime, job_id, outcome.status)


def _sent_message_contents(bot: AgentBot) -> list[dict[str, Any]]:
    assert bot.client is not None
    return [
        call.kwargs["content"]
        for call in bot.client.room_send.await_args_list
        if call.kwargs.get("message_type") == "m.room.message"
    ]


def _human_request(key: ConversationKey, event_id: str) -> ResponseRequest:
    target = _target(thread_id=key.thread_id, reply_to_event_id=event_id)
    envelope = replace(
        _envelope(target, source_event_id=event_id),
        origin=message_origin(sender_id=key.requester_id, requester_id=key.requester_id),
    )
    return ResponseRequest(
        thread_history=(),
        prompt="hello",
        response_envelope=envelope,
        sources=ResponseSources((event_id,), (event_id,)),
        user_id=key.requester_id,
    )


async def _admit_human_event(bot: AgentBot, key: ConversationKey, event_id: str) -> None:
    await bot.journal_principal().admit(
        InboundEvent(
            event_id=event_id,
            room_id=key.room_id,
            thread_id=key.thread_id,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=key.requester_id,
            origin_server_ts=1,
            source={"content": {"msgtype": "m.text", "body": "hello"}},
        ),
    )


def _matrix_message_context(tmp_path: Path, *, attachment_ids: tuple[str, ...] = ()) -> ToolRuntimeContext:
    MatrixMessageTools._recent_actions.clear()
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General"),
                "code": AgentConfig(display_name="Code"),
            },
        ),
        paths,
    )
    ids = entity_ids(config, paths)
    room_id = "!room:example.com"
    client = make_matrix_client_mock(user_id=ids["general"].full_id)
    room = nio.MatrixRoom(room_id, ids["general"].full_id)
    room.add_member(ids["general"].full_id, "General", None)
    room.add_member(ids["code"].full_id, "Code", None)
    room.add_member("@alice:example.com", "Alice", None)
    client.rooms = {room_id: room}
    reader = make_conversation_reader_mock()
    reader.latest_thread_event_id = make_latest_thread_event_id_mock("$thread:example.com")
    return make_test_tool_runtime_context(
        agent_name="general",
        requester_id="@alice:example.com",
        client=client,
        config=config,
        runtime_paths=paths,
        relations=make_relation_lookup(),
        conversation_reader=reader,
        room=room,
        storage_path=tmp_path,
        attachment_ids=attachment_ids,
        target=MessageTarget.resolve(room_id, "$thread:example.com", "$event:example.com"),
    )


def test_encryption_visible_metadata_hoists_suppress_push_only_when_true(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only an explicit boolean True suppress_push flag is exposed outside encryption."""
    assert encryption_visible_metadata({SUPPRESS_PUSH_KEY: True, STREAM_STATUS_KEY: "completed"}) == {
        STREAM_STATUS_KEY: "completed",
        SUPPRESS_PUSH_KEY: True,
    }
    assert encryption_visible_metadata({}) == {}
    assert encryption_visible_metadata({SUPPRESS_PUSH_KEY: False}) == {}
    assert encryption_visible_metadata({SUPPRESS_PUSH_KEY: "true"}) == {}
    assert encryption_visible_metadata({SUPPRESS_PUSH_KEY: True}) == {SUPPRESS_PUSH_KEY: True}
    assert encryption_visible_metadata({SILENT_SCHEDULE_CLEARTEXT_KEY: "true"}) == {}

    def fake_encrypt(
        _client: nio.AsyncClient,
        _room_id: str,
        _message_type: str,
        _content: dict[Any, Any],
    ) -> tuple[str, dict[str, Any]]:
        return "m.room.encrypted", {"ciphertext": "encrypted"}

    monkeypatch.setattr(nio.AsyncClient, "encrypt", fake_encrypt)
    client = MindRoomAsyncClient("https://example.com", "@mindroom_agent:example.com")
    event_type, encrypted = client.encrypt(
        "!room:example.com",
        SILENT_SCHEDULE_RUN_EVENT_TYPE,
        {SUPPRESS_PUSH_KEY: True, SILENT_SCHEDULE_CLEARTEXT_KEY: True},
    )
    assert event_type == "m.room.encrypted"
    assert encrypted[SUPPRESS_PUSH_KEY] is encrypted[SILENT_SCHEDULE_CLEARTEXT_KEY] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("room_encrypted", [False, True])
@pytest.mark.parametrize("is_edit", [False, True])
async def test_large_messages_preserve_suppress_push(*, is_edit: bool, room_encrypted: bool) -> None:
    """Oversized messages and edits keep io.mindroom.suppress_push on preview and edit wrapper."""
    body = "x" * 70_000
    base: dict[str, Any] = {
        "msgtype": "m.text",
        "body": body,
        STREAM_STATUS_KEY: "completed",
        SUPPRESS_PUSH_KEY: True,
    }
    content = build_edit_event_content(event_id="$orig", new_content=base, new_text=body) if is_edit else base

    prepared = await prepare_large_message(
        _UploadClient("mxc://example.com/sidecar"),
        "!room:example.com",
        content,
        room_encrypted=room_encrypted,
    )

    assert prepared[SUPPRESS_PUSH_KEY] is True
    if is_edit:
        assert prepared["m.new_content"][SUPPRESS_PUSH_KEY] is True


@pytest.mark.asyncio
async def test_has_working_jobs_for_conversation_states(tmp_path: Path) -> None:
    """Query distinguishes active, approval, follow-up, silent, consumed, cancelled, and capped jobs."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    key = _conversation_key(owner)
    silent_key = _conversation_key(owner, silent=True)
    try:
        assert not await _has_working_jobs_for_conversation(runtime, key)

        # Cancelled and follow-up-capped jobs do not trigger follow-ups.
        await _start_ended(runtime, "cancelled_job", BackgroundOutcome("cancelled"), owner)
        capped_source = _follow_up_event_id(key, (), _FOLLOW_UP_LIMIT)
        await _start_ended(
            runtime,
            "capped_job",
            BackgroundOutcome("completed", "done"),
            owner,
            source_event_id=capped_source,
        )
        assert not await _has_working_jobs_for_conversation(runtime, key)

        # Silent-schedule ended jobs get silent follow-ups with distinct IDs and stay isolated from visible turns.
        await _start_ended(
            runtime,
            "silent_job",
            BackgroundOutcome("completed", "done"),
            owner,
            source_kind=SILENT_SCHEDULE_SOURCE_KIND,
        )
        assert not await _has_working_jobs_for_conversation(runtime, key)
        assert await _has_working_jobs_for_conversation(runtime, silent_key)
        silent_ended = await runtime.ended_jobs(silent_key)
        silent_follow_up_id = next_follow_up_id(silent_key, silent_ended)
        assert not await _has_working_jobs_for_conversation(
            runtime,
            silent_key,
            current_follow_up_id=silent_follow_up_id,
        )

        # Unconsumed ended follow-up job returns True unless matching current or already-settled follow-up.
        await _start_ended(runtime, "ended_job", BackgroundOutcome("completed", "done"), owner)
        assert await _has_working_jobs_for_conversation(runtime, key)
        ended_snapshot = await runtime.ended_jobs(key)
        follow_up_id = next_follow_up_id(key, [j for j in ended_snapshot if j.job_id == "ended_job"])
        assert not await _has_working_jobs_for_conversation(runtime, key, current_follow_up_id=follow_up_id)

        async def settled(event_id: str) -> bool:
            return event_id == follow_up_id

        assert not await _has_working_jobs_for_conversation(runtime, key, is_follow_up_settled=settled)

        # A second ended job changes the follow-up digest so a new follow-up will still run.
        await _start_ended(runtime, "ended_job_2", BackgroundOutcome("completed", "done2"), owner)
        assert await _has_working_jobs_for_conversation(runtime, key, current_follow_up_id=follow_up_id)

        for jid in ("ended_job", "ended_job_2"):
            waited = await runtime.wait(jid, owner=owner, depth=0, timeout=0)
            await runtime.acknowledge_wait(jid, waited.claim)
        assert not await _has_working_jobs_for_conversation(runtime, key)

        # Active running job returns True; any awaiting_approval job overrides it to False immediately.
        await _start_forever(runtime, "running_job", owner)
        assert await _has_working_jobs_for_conversation(runtime, key)

        await _start_awaiting_approval(runtime, "approval_job", owner)
        assert not await _has_working_jobs_for_conversation(runtime, key)
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_has_working_jobs_for_reply(tmp_path: Path) -> None:
    """Reply-level helper handles missing runtime, silent isolation, current follow-ups, and settled checks."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    key = _conversation_key(owner)
    target = MessageTarget.resolve(key.room_id, key.thread_id, "$msg-1")
    visible_envelope = replace(
        _envelope(target, source_event_id="$msg-1"),
        origin=message_origin(sender_id=key.requester_id, requester_id=key.requester_id),
    )
    silent_envelope = replace(
        visible_envelope,
        origin=replace(visible_envelope.origin, source_kind=SILENT_SCHEDULE_SOURCE_KIND),
    )
    try:
        assert not await has_working_jobs_for_reply(
            None,
            agent_name=key.recipient,
            target=target,
            envelope=visible_envelope,
        )

        await _start_ended(
            runtime,
            "silent_ended",
            BackgroundOutcome("completed", "done"),
            owner,
            source_kind=SILENT_SCHEDULE_SOURCE_KIND,
        )
        assert not await has_working_jobs_for_reply(
            runtime,
            agent_name=key.recipient,
            target=target,
            envelope=visible_envelope,
        )
        assert await has_working_jobs_for_reply(
            runtime,
            agent_name=key.recipient,
            target=target,
            envelope=silent_envelope,
        )

        await _start_ended(runtime, "visible_ended", BackgroundOutcome("completed", "done"), owner)
        follow_up_id = next_follow_up_id(key, await runtime.ended_jobs(key))
        follow_up_env = follow_up_envelope(
            key,
            follow_up_id=follow_up_id,
            sender_id="@mindroom_general:example.com",
            prompt="follow up",
        )
        assert not await has_working_jobs_for_reply(
            runtime,
            agent_name=key.recipient,
            target=target,
            envelope=follow_up_env,
        )

        async def settled(event_id: str) -> bool:
            return event_id == follow_up_id

        assert not await has_working_jobs_for_reply(
            runtime,
            agent_name=key.recipient,
            target=target,
            envelope=visible_envelope,
            is_follow_up_settled=settled,
        )
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_delivery_gateway_default_suppress_final_push_is_noop(tmp_path: Path) -> None:
    """DeliveryGateway leaves push unsuppressed when should_suppress_final_push is omitted (None)."""
    bot = _bot(tmp_path)
    key = _runner_key(bot)
    owner = _runner_owner(key)
    runtime = await _runner_runtime(bot, tmp_path)
    try:
        await _start_forever(runtime, "bg_running", owner)
        target = _target(thread_id=key.thread_id, reply_to_event_id="$msg-1")
        envelope = replace(
            _envelope(target, source_event_id="$msg-1"),
            origin=message_origin(sender_id=key.requester_id, requester_id=key.requester_id),
        )
        identity = ResponseIdentity(
            response_kind="agent",
            response_envelope=envelope,
            correlation_id="$msg-1",
            turn_id="$msg-1",
            sources=ResponseSources(("$msg-1",), ("$msg-1",)),
        )
        base = bot._delivery_gateway.deps
        default_deps = DeliveryGatewayDeps(
            runtime=base.runtime,
            runtime_paths=base.runtime_paths,
            agent_name=base.agent_name,
            logger=base.logger,
            resolver=base.resolver,
            response_hooks=base.response_hooks,
            outbox=base.outbox,
            turn_handoff=base.turn_handoff,
        )
        assert default_deps.should_suppress_final_push is None
        gateway = DeliveryGateway(default_deps)
        extra_content: dict[str, Any] = {}
        await gateway._maybe_suppress_final_push(
            extra_content,
            target=target,
            identity=identity,
            has_interactive_prompt=False,
        )
        assert SUPPRESS_PUSH_KEY not in extra_content
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_workflow_node_awaiting_approval_does_not_suppress_push(tmp_path: Path) -> None:
    """A running parent workflow with a workflow-node child awaiting approval puts the thread in Needs You."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    key = _conversation_key(owner)
    try:
        await _start_forever(runtime, "parent_workflow", owner, kind="workflow", adapter={"workflow": "deploy"})
        assert await _has_working_jobs_for_conversation(runtime, key)

        await _start_awaiting_approval(
            runtime,
            "wf_node_approval",
            owner,
            kind="delegation",
            adapter={"child": {"workflow_run_id": "wf-1"}, "wait": "approval"},
        )
        assert not await _has_working_jobs_for_conversation(runtime, key)
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_silent_workflow_child_approval_preserves_source_kind_and_isolates_visible_conversation(
    tmp_path: Path,
) -> None:
    """Workflow-node children inherit a silent parent workflow's source_kind without leaking into visible turns."""
    runtime = await tool_job_runtime(tmp_path)
    context = _matrix_message_context(tmp_path)
    context.config.agents["general"].tools = ["workflow"]
    context.config.agents["general"].delegate_to = ["code"]
    owner = context.execution_identity
    visible_key = _conversation_key(owner, silent=False)
    silent_key = _conversation_key(owner, silent=True)
    store = WorkflowRunStore(tmp_path / "workflow_runs.sqlite3")
    seen_context_source_kinds: list[str | None] = []

    def fake_delegation_job(child: DelegationChild, *, job_id: str, **_kwargs: object) -> JobSpec:
        active_ctx = get_tool_runtime_context()
        seen_context_source_kinds.append(None if active_ctx is None else active_ctx.source_kind)
        return JobSpec(
            tool_name="run_subagent",
            kind="delegation",
            adapter={"child": {"workflow_run_id": child.workflow_run_id}, "wait": "approval"},
            operation=partial(awaiting_approval, runtime, job_id),
        )

    try:
        # Running silent parent workflow + independent visible running job.
        await _start_forever(
            runtime,
            "silent_workflow",
            owner,
            kind="workflow",
            adapter={"workflow": "nightly"},
            source_kind=SILENT_SCHEDULE_SOURCE_KIND,
        )
        await _start_forever(runtime, "visible_job", owner)
        assert await _has_working_jobs_for_conversation(runtime, silent_key)
        assert await _has_working_jobs_for_conversation(runtime, visible_key)

        run, _ = store.reserve_run(
            WorkflowRun(
                run_id=new_workflow_run_id(),
                agent_name=context.agent_name,
                owner_user_id=context.requester_id,
                room_id=context.room_id,
                thread_root_event_id=context.resolved_thread_id,
                execution_identity=serialize_tool_execution_identity(owner),
                persona=None,
                title=None,
                source="pass",
                source_digest="digest",
                args=None,
                max_concurrent=4,
                max_cost_usd=None,
                resource_profile=None,
                runtime_seconds_left=None,
                origin_job_id="silent_workflow",
                owner="silent_workflow",
                job_id="silent_workflow",
            ),
        )
        node = store.put_node(
            WorkflowNode(
                run_id=run.run_id,
                key="@0",
                kind="agent",
                lane="main",
                idx=0,
                digest="d1",
                request={"agent": "code", "prompt": "check"},
                attempt=0,
                label="check",
            ),
            epoch=run.epoch,
        )
        # Rebuilt workflow contexts arrive with source_kind=None; launch_child must inherit the parent job's.
        assert context.source_kind is None
        engine = cast(
            "WorkflowEngine",
            SimpleNamespace(
                admit_node_turn=AsyncMock(return_value=NodeAdmission(None, None)),
                authorize=lambda _run: context,
                agents=lambda: AgentRuntime(runtime, context.config, context.runtime_paths),
                store=store,
            ),
        )
        with patch("mindroom.workflow_runs.agent_nodes.delegation_call_job", side_effect=fake_delegation_job):
            launched = await launch_child(engine, run, node, run.epoch, jobs=runtime)

        assert launched.handle is not None
        child_job_id = launched.handle.ref
        await wait_for_status(runtime, child_job_id, "awaiting_approval")
        child_job = runtime.retained_job(child_job_id)
        assert child_job is not None
        assert child_job.source_kind == SILENT_SCHEDULE_SOURCE_KIND
        assert seen_context_source_kinds == [SILENT_SCHEDULE_SOURCE_KIND]

        # Silent query surfaces Needs You (False); visible query still sees its own running work (True).
        assert not await _has_working_jobs_for_conversation(runtime, silent_key)
        assert await _has_working_jobs_for_conversation(runtime, visible_key)

        # Clicking Resume starts a visible workflow job (source_kind=None) on the same run: its retained
        # current job_id must win over the silent origin_job_id so the resumed child's approval surfaces
        # on the visible conversation instead of staying hidden as silent_scheduled.
        await _start_forever(
            runtime,
            "resumed_workflow",
            owner,
            kind="workflow",
            adapter={"workflow": "nightly"},
            source_kind=None,
        )
        resumed_run = replace(run, job_id="resumed_workflow", owner="resumed_workflow")
        resumed_node = store.put_node(
            WorkflowNode(
                run_id=run.run_id,
                key="@1",
                kind="agent",
                lane="main",
                idx=1,
                digest="d2",
                request={"agent": "code", "prompt": "resume check"},
                attempt=0,
                label="resume check",
            ),
            epoch=run.epoch,
        )
        with patch("mindroom.workflow_runs.agent_nodes.delegation_call_job", side_effect=fake_delegation_job):
            resumed_launched = await launch_child(
                engine,
                resumed_run,
                resumed_node,
                run.epoch,
                jobs=runtime,
            )

        assert resumed_launched.handle is not None
        resumed_child_id = resumed_launched.handle.ref
        await wait_for_status(runtime, resumed_child_id, "awaiting_approval")
        resumed_child = runtime.retained_job(resumed_child_id)
        assert resumed_child is not None
        assert resumed_child.source_kind is None
        assert seen_context_source_kinds == [SILENT_SCHEDULE_SOURCE_KIND, None]
        assert not await _has_working_jobs_for_conversation(runtime, visible_key)
    finally:
        await runtime.shutdown()


async def _start_service_for_push_scenario(
    runtime: ToolJobRuntime,
    owner: ToolExecutionIdentity,
    scenario: str,
) -> None:
    key = _conversation_key(owner)
    adapter = {"service": True}
    if scenario == "service_awaiting_approval":
        await _start_awaiting_approval(runtime, "service", owner, adapter=adapter)
        assert (await runtime.conversation_working_state(key)).awaiting_approval
    elif scenario == "ended_service":
        await _start_ended(runtime, "service", BackgroundOutcome("completed", "exited"), owner, adapter=adapter)
        assert not (await runtime.conversation_working_state(key)).ended_jobs
    else:
        await _start_forever(runtime, "service", owner, adapter=adapter)
        assert not (await runtime.conversation_working_state(key)).has_active
        if scenario == "service_with_running_job":
            await _start_forever(runtime, "work", owner)
        elif scenario == "service_with_ended_job":
            await _start_ended(runtime, "work", BackgroundOutcome("completed", "done"), owner)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize(
    ("scenario", "expect_suppressed"),
    [
        ("running_job", True),
        ("no_jobs", False),
        ("awaiting_approval", False),
        ("running_service", False),
        ("ended_service", False),
        ("service_with_running_job", True),
        ("service_with_ended_job", True),
        ("service_awaiting_approval", False),
        ("interactive_with_running_job", False),
        ("error_with_running_job", False),
    ],
)
async def test_final_delivery_suppress_push(
    tmp_path: Path,
    *,
    streaming: bool,
    scenario: str,
    expect_suppressed: bool,
) -> None:
    """Streamed and non-streamed final replies suppress push only for normal replies with active working jobs."""
    bot = _bot(tmp_path)
    await bot._take_over_replies()
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    owner = _runner_owner(key)
    runtime = await _runner_runtime(bot, tmp_path)

    async def stream(
        _ctx: ResponseTurnContext,
        *_args: object,
        sinks: TurnSinks | None = None,
        **_kwargs: object,
    ) -> AsyncIterator[object]:
        if scenario == "interactive_with_running_job":
            payload = json.dumps(
                {
                    "question": "Proceed?",
                    "options": [{"emoji": "👍", "label": "Yes", "value": "yes"}],
                },
            )
            yield f"```interactive\n{payload}\n```"
            return
        if scenario == "error_with_running_job":
            if sinks is not None:
                publish_error_run_metadata(sinks)
            yield FailedReply("Something went wrong.", RuntimeError("boom"))
            return
        yield "Working on it."

    try:
        if scenario in {"running_job", "interactive_with_running_job", "error_with_running_job"}:
            await _start_forever(runtime, "bg_running", owner)
        elif scenario == "awaiting_approval":
            await _start_awaiting_approval(runtime, "bg_approval", owner)
        elif "service" in scenario:
            await _start_service_for_push_scenario(runtime, owner, scenario)

        event_id = "$human-1"
        await _admit_human_event(bot, key, event_id)
        with patch_response_runner_module(
            stream_agent_response=stream,
            should_use_streaming=AsyncMock(return_value=streaming),
            typing_indicator=_noop_typing,
        ):
            await runner.generate_response(_human_request(key, event_id))

        sent = _sent_message_contents(bot)
        assert sent
        for progress_content in sent[:-1]:
            assert SUPPRESS_PUSH_KEY not in progress_content
        final_content = sent[-1]
        assert (final_content.get(SUPPRESS_PUSH_KEY) is True) is expect_suppressed
        if isinstance(new_content := final_content.get("m.new_content"), dict):
            assert (new_content.get(SUPPRESS_PUSH_KEY) is True) is expect_suppressed
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("case", ["collected", "uncollected", "still_running"])
async def test_job_follow_up_final_delivery_suppress_push(
    tmp_path: Path,
    *,
    streaming: bool,
    case: str,
) -> None:
    """Final JOB_FOLLOW_UP replies notify whether jobs were collected or left uncollected, unless work remains."""
    bot = _bot(tmp_path)
    await bot._take_over_replies()
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    key = _runner_key(bot)
    owner = _runner_owner(key)
    runtime = await _runner_runtime(bot, tmp_path)

    async def stream(_ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
        if case == "collected":
            waited = await runtime.wait("job_1", owner=owner, depth=0, timeout=0)
            await runtime.acknowledge_wait("job_1", waited.claim)
        yield "Follow-up summary."

    try:
        await _start_ended(runtime, "job_1", BackgroundOutcome("completed", "done"), owner)
        if case == "still_running":
            await _start_forever(runtime, "job_2", owner)

        ended = await runtime.ended_jobs(key)
        follow_up_id = next_follow_up_id(key, ended)
        await bot.journal_principal().admit(
            follow_up_event(key, follow_up_id, sender_id=bot.matrix_id.full_id, now_ms=1),
        )
        event = await bot.journal_principal().load_event(follow_up_id)
        assert event is not None

        with patch_response_runner_module(
            stream_agent_response=stream,
            should_use_streaming=AsyncMock(return_value=streaming),
            typing_indicator=_noop_typing,
        ):
            await runner._run_job_follow_up(event)

        sent = _sent_message_contents(bot)
        assert sent
        assert (sent[-1].get(SUPPRESS_PUSH_KEY) is True) is (case == "still_running")

        if case == "uncollected":
            # A later human turn must not suppress push because of the already-settled follow-up.
            async def human_stream(_ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[str]:
                yield "Normal reply."

            await _admit_human_event(bot, key, "$human-later")
            with patch_response_runner_module(
                stream_agent_response=human_stream,
                should_use_streaming=AsyncMock(return_value=streaming),
                typing_indicator=_noop_typing,
            ):
                await runner.generate_response(_human_request(key, "$human-later"))

            assert SUPPRESS_PUSH_KEY not in _sent_message_contents(bot)[-1]
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("recipient", "expect_suppressed"), [("code", True), ("general", True), (None, False)])
async def test_matrix_message_suppresses_push_only_for_agent_handoffs(
    tmp_path: Path,
    *,
    recipient: str | None,
    expect_suppressed: bool,
) -> None:
    """matrix_message sets io.mindroom.suppress_push on recipient handoffs and omits it for human messages."""
    context = _matrix_message_context(tmp_path)
    tool = MatrixMessageTools()
    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$sent")),
        ) as mock_send,
        tool_runtime_context(context),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="Please handle this task.",
                recipient=recipient,
            ),
        )

    assert payload["status"] == "ok"
    sent_content = mock_send.await_args.args[2]
    assert (sent_content.get(SUPPRESS_PUSH_KEY) is True) is expect_suppressed


@pytest.mark.asyncio
@pytest.mark.parametrize(("recipient", "expect_suppressed"), [("code", True), (None, False)])
async def test_matrix_message_attachments_suppress_push_only_for_agent_handoffs(
    tmp_path: Path,
    *,
    recipient: str | None,
    expect_suppressed: bool,
) -> None:
    """Attachments sent with a recipient handoff suppress push; ordinary human file sends do not."""
    sample_file = tmp_path / "report.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(tmp_path, sample_file, kind="file", attachment_id="att_handoff")
    assert attachment is not None
    context = _matrix_message_context(tmp_path, attachment_ids=("att_handoff",))

    tool = MatrixMessageTools()
    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$sent")),
        ) as mock_send,
        patch_send_file_outcome() as mock_send_file,
        tool_runtime_context(context),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="See attached file.",
                recipient=recipient,
                attachments=["att_handoff"],
            ),
        )

    assert payload["status"] == "ok"
    expected_attachment_extra: dict[str, Any] = {SKIP_MENTIONS_KEY: True}
    if expect_suppressed:
        expected_attachment_extra[SUPPRESS_PUSH_KEY] = True
    assert mock_send_file.await_args.kwargs["extra_content"] == expected_attachment_extra
    assert (mock_send.await_args.args[2].get(SUPPRESS_PUSH_KEY) is True) is expect_suppressed
