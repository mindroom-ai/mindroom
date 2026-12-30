"""Tests for shared schedule entrypoint and scheduler tool."""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest

import mindroom.tools  # noqa: F401
from mindroom.agents import create_agent
from mindroom.approval.manager import ApprovalManager
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.custom_tools.scheduler import SchedulerTools
from mindroom.event_journal.scheduled_approvals import ScheduledCall, ScheduledCallClaim
from mindroom.hooks.context import HookBindings
from mindroom.matrix.room_membership import ensure_room_membership_synced
from mindroom.matrix_content_keys import SILENT_SCHEDULE_NO_REPLY_TOKEN
from mindroom.message_target import MessageTarget
from mindroom.scheduling.errors import ScheduledTaskNotFoundError, SchedulingError
from mindroom.scheduling.tasks import _extract_mentioned_agents_from_text
from mindroom.tool_approval_grants import EXACT_ARGUMENTS
from mindroom.tool_system.invocation import CallResult, ToolCallContext, run_tool_call
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import (
    ToolRuntimeContext,
    tool_runtime_context,
)
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions, default_capability_denial_message
from tests.agent_tool_helpers import toolkit_offers
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.fakes.scripted_model import ScriptedModel
from tests.identity_helpers import entity_ids
from tests.minimal_agent_fixtures import ScriptedProvider, offered_tools
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.scheduling_helpers import serve_empty_schedule_slots
from tests.support.turn_mocks import install_model_providers
from tests.test_agent_cli_shell_access import running_api  # noqa: F401 - pytest fixture
from tests.test_agent_cli_standard_mode import _call_and_wait, _helper_runtime, _respond, _tool_outputs
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from mindroom.agent_cli.session import TurnToolRegistry
    from mindroom.agent_loop.build import AgentBuild
    from mindroom.config.models import ToolDeferMode


def _bind_runtime_paths(config: Config) -> Config:
    return bind_runtime_paths(config, test_runtime_paths(Path(tempfile.mkdtemp())))


def _general_config() -> Config:
    return _bind_runtime_paths(Config(agents={"general": AgentConfig(display_name="General Agent")}))


def _make_context(config: Config, *, matrix_admin: object | None = None) -> ToolRuntimeContext:
    client = make_matrix_client_mock()
    serve_empty_schedule_slots(client)
    return make_test_tool_runtime_context(
        agent_name="general",
        target=MessageTarget.resolve(
            room_id="!room:localhost",
            thread_id="$thread",
            reply_to_event_id=None,
        ),
        requester_id="@user:localhost",
        client=client,
        config=config,
        runtime_paths=runtime_paths_for(config),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        room=MagicMock(),
        storage_path=None,
        hooks=HookBindings(matrix_admin=matrix_admin),
    )


def _build_agent(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    *,
    agent_name: str = "general",
    supports_native_tool_approval: bool = True,
    agent_mode: str = "standard",
) -> AgentBuild:
    install_model_providers(monkeypatch, {"default": ScriptedModel([])})
    paths = runtime_paths_for(config)
    return create_agent(
        agent_name,
        config,
        paths,
        None,
        supports_native_tool_approval=supports_native_tool_approval,
        agent_mode=agent_mode,  # type: ignore[arg-type]
        knowledge=None,
        model=turn_model(config, paths, agent_name),
        plugins=config_plugins(config, paths),
    )


def test_extract_mentioned_agents_from_text() -> None:
    """Agent mentions should be extracted from scheduling text."""
    config = _general_config()
    result = _extract_mentioned_agents_from_text(
        "in 5 minutes @general check deployment",
        config,
        runtime_paths_for(config),
    )
    expected_agent = entity_ids(config, runtime_paths_for(config))["general"]
    assert result == [expected_agent]


def test_no_scheduled_mentions_need_no_prepared_accounts(tmp_path: Path) -> None:
    """Plain scheduling text does not require looking up any Matrix accounts."""
    config = Config(agents={"general": AgentConfig(display_name="General Agent")})

    assert _extract_mentioned_agents_from_text("remind me tomorrow", config, test_runtime_paths(tmp_path)) == []


def test_scheduler_tool_schema_and_delivery_contracts() -> None:
    """The consolidated scheduler schema exposes action enum and documents delivery & silent contracts."""
    function = toolkit_offers(SchedulerTools(), "scheduler")

    assert set(function.parameters["required"]) == {"action"}
    properties = function.parameters["properties"]
    assert properties["action"]["enum"] == ["create", "edit", "list", "cancel"]
    new_thread_description = properties["new_thread"]["description"].lower()
    silent_description = properties["silent"]["description"].lower()
    assert "required" in new_thread_description
    assert "silent" in new_thread_description
    assert "room-level root" in new_thread_description
    assert "hidden" in silent_description
    assert "whitespace" in silent_description
    assert SILENT_SCHEDULE_NO_REPLY_TOKEN.lower() in silent_description
    assert "findings" in silent_description
    assert "failures" in silent_description
    assert "defaults to `false`" in silent_description


@pytest.mark.asyncio
async def test_scheduler_tool_create_uses_shared_backend() -> None:
    """Create action should call the scheduling backend path, running saved tasks on the orchestrator's runtime."""
    tools = SchedulerTools()
    config = _general_config()
    orchestrator = MagicMock()
    context = replace(
        _make_context(config),
        target=MessageTarget.resolve(room_id="!room:localhost", thread_id="$thread", reply_to_event_id="$answered"),
        config_provider=lambda: config,
        orchestrator=orchestrator,
    )

    with (
        patch(
            "mindroom.custom_tools.scheduler.schedule_task",
            new=AsyncMock(return_value="✅ Scheduled"),
        ) as mock_schedule,
        tool_runtime_context(context),
    ):
        result = await tools.scheduler(
            action="create",
            message="check deployment",
            new_thread=False,
            execute_at="2026-11-25T15:00:00Z",
        )
        new_thread_result = await tools.scheduler(
            action="create",
            message="check deployment",
            new_thread=True,
            delay_seconds=3600,
            description="Hourly check",
            timezone="America/Los_Angeles",
            silent=True,
        )
        limited_result = await tools.scheduler(
            action="create",
            message="poll the queue",
            new_thread=False,
            cron="*/25 * * * *",
            history_limit=0,
            model="cheap",
            skip_if_running=False,
        )

    assert result == "✅ Scheduled"
    assert new_thread_result == "✅ Scheduled"
    assert limited_result == "✅ Scheduled"
    assert mock_schedule.await_count == 3
    first_call = mock_schedule.await_args_list[0].kwargs.copy()
    second_call = mock_schedule.await_args_list[1].kwargs.copy()
    third_call = mock_schedule.await_args_list[2].kwargs.copy()
    for call_kwargs in (first_call, second_call, third_call):
        assert call_kwargs.pop("context") == context
    assert first_call == {
        "message": "check deployment",
        "new_thread": False,
        "execute_at": "2026-11-25T15:00:00Z",
        "delay_seconds": None,
        "cron": None,
        "description": None,
        "timezone": None,
        "history_limit": None,
        "silent": False,
        "model": None,
        "skip_if_running": None,
    }
    assert second_call == {
        "message": "check deployment",
        "new_thread": True,
        "execute_at": None,
        "delay_seconds": 3600,
        "cron": None,
        "description": "Hourly check",
        "timezone": "America/Los_Angeles",
        "history_limit": None,
        "silent": True,
        "model": None,
        "skip_if_running": None,
    }
    assert third_call == {
        "message": "poll the queue",
        "new_thread": False,
        "execute_at": None,
        "delay_seconds": None,
        "cron": "*/25 * * * *",
        "description": None,
        "timezone": None,
        "history_limit": 0,
        "silent": False,
        "model": "cheap",
        "skip_if_running": False,
    }


@pytest.mark.asyncio
async def test_scheduler_tool_reuses_failed_turn_membership_snapshot() -> None:
    """A turn-bound scheduler runtime must not retry its failed membership refresh."""
    requester_id = "@user:localhost"
    config = _bind_runtime_paths(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            administrators=[requester_id],
        ),
    )
    general_id = entity_ids(config, runtime_paths_for(config))["general"]
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id=general_id.full_id)
    room.add_member(general_id.full_id, "General Agent", None)
    room.add_member(requester_id, "User", None)
    client = AsyncMock()
    client.joined_members.side_effect = TimeoutError("membership lookup timed out")
    context = replace(
        _make_context(config),
        client=client,
        requester_id=requester_id,
        room=room,
        membership_turn_id="$turn",
    )

    assert not await ensure_room_membership_synced(client, room, sender_id=requester_id)

    candidates = await context.responder_candidates_for_current_room(room, requester_id)

    assert candidates == [general_id]
    assert client.joined_members.await_count == 1


@pytest.mark.asyncio
async def test_scheduler_tool_uses_current_config_for_authorization() -> None:
    """A long-lived tool context must not schedule with its construction-time policy."""
    tools = SchedulerTools()
    old_config = _general_config()
    current_config = bind_runtime_paths(
        Config(
            timezone="America/Los_Angeles",
            agents={"general": AgentConfig(display_name="Current Agent", rooms=["!room:localhost"])},
        ),
        runtime_paths_for(old_config),
    )
    general_id = entity_ids(current_config, runtime_paths_for(old_config))["general"]
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id=general_id.full_id)
    room.add_member(general_id.full_id, "Current Agent", None)
    room.members_synced = True
    client = make_matrix_client_mock(user_id=general_id.full_id)
    serve_empty_schedule_slots(client)
    client.room_put_state = AsyncMock(return_value=nio.RoomPutStateResponse("$state", "!room:localhost"))
    context = replace(
        _make_context(old_config),
        client=client,
        room=room,
        config_provider=lambda: current_config,
    )

    with tool_runtime_context(context):
        result = await tools.scheduler(action="create", message="check deployment", new_thread=False, cron="0 9 * * *")

    assert "America/Los_Angeles" in result


@pytest.mark.asyncio
async def test_scheduler_tool_edit_calls_backend() -> None:
    """Edit action should call edit_scheduled_task with correct arguments."""
    tools = SchedulerTools()
    config = _general_config()
    context = replace(_make_context(config), config_provider=lambda: config)

    with (
        patch(
            "mindroom.custom_tools.scheduler.edit_scheduled_task",
            new=AsyncMock(return_value="✅ Updated task `task123`."),
        ) as mock_edit,
        tool_runtime_context(context),
    ):
        result = await tools.scheduler(
            action="edit",
            task_id="task123",
            message="check deployment",
            execute_at="2026-11-25T09:00:00Z",
        )
        limited_result = await tools.scheduler(
            action="edit",
            task_id="task123",
            description="Updated label",
            history_limit=5,
            silent=True,
        )
        visible_result = await tools.scheduler(
            action="edit",
            task_id="task123",
            cron="0 10 * * *",
            timezone="America/Los_Angeles",
            clear_history_limit=True,
            silent=False,
            model="cheap",
            skip_if_running=False,
        )

    assert "Updated" in result
    assert "Updated" in limited_result
    assert "Updated" in visible_result
    assert mock_edit.await_count == 3
    first_call = mock_edit.await_args_list[0].kwargs.copy()
    second_call = mock_edit.await_args_list[1].kwargs.copy()
    third_call = mock_edit.await_args_list[2].kwargs.copy()
    for call_kwargs in (first_call, second_call, third_call):
        assert call_kwargs.pop("context") == context
    assert first_call == {
        "task_id": "task123",
        "message": "check deployment",
        "description": None,
        "execute_at": "2026-11-25T09:00:00Z",
        "delay_seconds": None,
        "cron": None,
        "timezone": None,
        "history_limit": None,
        "clear_history_limit": False,
        "silent": None,
        "model": None,
        "skip_if_running": None,
    }
    assert second_call == {
        "task_id": "task123",
        "message": None,
        "description": "Updated label",
        "execute_at": None,
        "delay_seconds": None,
        "cron": None,
        "timezone": None,
        "history_limit": 5,
        "clear_history_limit": False,
        "silent": True,
        "model": None,
        "skip_if_running": None,
    }
    assert third_call == {
        "task_id": "task123",
        "message": None,
        "description": None,
        "execute_at": None,
        "delay_seconds": None,
        "cron": "0 10 * * *",
        "timezone": "America/Los_Angeles",
        "history_limit": None,
        "clear_history_limit": True,
        "silent": False,
        "model": "cheap",
        "skip_if_running": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("restricted", [False, True])
async def test_scheduler_tool_list_calls_backend(restricted: bool) -> None:
    """List action should call list_scheduled_tasks with correct arguments."""
    config = _general_config()
    context = replace(
        _make_context(config),
        turn_restrictions=TurnRestrictions(
            denied=frozenset({AUTOMATION_WRITE_CAPABILITY}) if restricted else frozenset(),
        ),
    )

    with (
        patch(
            "mindroom.custom_tools.scheduler.list_scheduled_tasks",
            new=AsyncMock(return_value="**Scheduled Tasks:**\n• `abc` - in 5 minutes"),
        ) as mock_list,
        tool_runtime_context(context),
    ):
        result = await _call("scheduler", {"action": "list"}, context=context)

    assert result.status == "ok"
    assert "Scheduled Tasks" in str(result.value)
    mock_list.assert_awaited_once_with(
        client=context.client,
        room_id=context.room_id,
        runtime_paths=context.runtime_paths,
        thread_id=context.resolved_thread_id,
        config=context.config,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "backend", "args"),
    [
        (
            "scheduler",
            "schedule_task",
            {"action": "create", "message": "Check CI", "new_thread": False, "delay_seconds": 60},
        ),
        ("scheduler", "edit_scheduled_task", {"action": "edit", "task_id": "task", "message": "Check CI"}),
        ("scheduler", "cancel_scheduled_task", {"action": "cancel", "task_id": "task"}),
        ("scheduler", "schedule_task", {"action": "unknown"}),
        ("scheduler", "schedule_task", {}),
        ("schedule_tool_call", "prepare_scheduled_call", {}),
        ("run_scheduled_call", "run_scheduled_call", {"task_id": "task"}),
    ],
)
async def test_scheduler_watch_turn_refuses_mutation_before_backend(
    name: str,
    backend: str,
    args: dict[str, object],
) -> None:
    """Restricted turns cannot change schedules or run scheduled calls, even with malformed arguments."""
    context = replace(
        _make_context(_general_config()),
        turn_restrictions=TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY})),
    )
    with (
        patch(f"mindroom.custom_tools.scheduler.{backend}", new_callable=AsyncMock) as mutate,
        tool_runtime_context(context),
    ):
        result = await _call(name, args, context=context)
    assert result.status == "denied"
    assert result.failure_text == default_capability_denial_message(AUTOMATION_WRITE_CAPABILITY)
    mutate.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduler_tool_cancel_calls_backend() -> None:
    """Cancel action should call cancel_scheduled_task with correct arguments, ending the runner on the orchestrator's runtime."""
    tools = SchedulerTools()
    config = _general_config()
    orchestrator = MagicMock()
    context = replace(_make_context(config), orchestrator=orchestrator)

    with (
        patch(
            "mindroom.custom_tools.scheduler.cancel_scheduled_task",
            new=AsyncMock(return_value="✅ Cancelled task `task123`"),
        ) as mock_cancel,
        tool_runtime_context(context),
    ):
        result = await tools.scheduler(action="cancel", task_id="task123")

    assert "Cancelled" in result
    mock_cancel.assert_awaited_once_with(
        client=context.client,
        room_id=context.room_id,
        task_id="task123",
        runtime_paths=context.runtime_paths,
        task_runtime=orchestrator.scheduled_tasks,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected_match"),
    [
        # create: missing required params or disallowed params
        ({"action": "create", "new_thread": False, "delay_seconds": 60}, "`message` is required"),
        ({"action": "create", "message": "   ", "new_thread": False, "delay_seconds": 60}, "`message` is required"),
        ({"action": "create", "message": "ping", "delay_seconds": 60}, "`new_thread` is required"),
        ({"action": "create", "task_id": "t1", "message": "ping", "new_thread": False}, "`task_id`"),
        (
            {"action": "create", "message": "ping", "new_thread": False, "clear_history_limit": True},
            "`clear_history_limit`",
        ),
        # edit: missing task_id or disallowed new_thread
        ({"action": "edit", "message": "updated"}, "`task_id` is required"),
        ({"action": "edit", "task_id": "  ", "message": "updated"}, "`task_id` is required"),
        ({"action": "edit", "task_id": "t1", "new_thread": False}, "`new_thread`"),
        # list: rejects any non-default param
        ({"action": "list", "task_id": "t1"}, "`task_id`"),
        ({"action": "list", "new_thread": False}, "`new_thread`"),
        ({"action": "list", "silent": False}, "`silent`"),
        ({"action": "list", "skip_if_running": False}, "`skip_if_running`"),
        ({"action": "list", "clear_history_limit": True}, "`clear_history_limit`"),
        ({"action": "list", "delay_seconds": 60}, "`delay_seconds`"),
        # cancel: missing task_id or any extra param
        ({"action": "cancel"}, "`task_id` is required"),
        ({"action": "cancel", "task_id": "   "}, "`task_id` is required"),
        ({"action": "cancel", "task_id": "t1", "message": "nope"}, "`message`"),
        ({"action": "cancel", "task_id": "t1", "silent": False}, "`silent`"),
        ({"action": "cancel", "task_id": "t1", "skip_if_running": True}, "`skip_if_running`"),
        ({"action": "cancel", "task_id": "t1", "clear_history_limit": True}, "`clear_history_limit`"),
    ],
)
async def test_scheduler_tool_validates_action_parameters(
    kwargs: dict[str, object],
    expected_match: str,
) -> None:
    """Mismatched or missing parameters per action fail cleanly with SchedulingError."""
    tools = SchedulerTools()
    config = _general_config()

    with (
        tool_runtime_context(_make_context(config)),
        pytest.raises(SchedulingError, match=expected_match),
    ):
        await tools.scheduler(**kwargs)  # type: ignore[arg-type]


async def _call(
    name: str,
    arguments: dict[str, object],
    *,
    context: ToolRuntimeContext | None = None,
) -> CallResult:
    """Run an adapted scheduler function, with live policy when a conversation is supplied."""
    middleware = (
        () if context is None else (build_tool_hook_middleware(context.hooks, context.config, context.runtime_paths),)
    )
    return await run_tool_call(
        toolkit_offers(SchedulerTools(), name),
        arguments,
        ToolCallContext(run_id="run", session_id="session", call_id="call-1", user_id=None),
        middleware=middleware,
    )


_NEEDS_ROOM = [
    ("scheduler", {"action": "create", "message": "check logs", "new_thread": False, "delay_seconds": 600}),
    (
        "schedule_tool_call",
        {
            "tool_name": "post_slack_message",
            "arguments_json": "{}",
            "execute_at": "2030-01-02T09:00:00-05:00",
            "description": "Morning DM",
        },
    ),
    ("scheduler", {"action": "edit", "task_id": "task123", "delay_seconds": 600}),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        *_NEEDS_ROOM,
        ("scheduler", {"action": "list"}),
        ("scheduler", {"action": "cancel", "task_id": "task123"}),
        ("run_scheduled_call", {"task_id": "task123"}),
    ],
)
async def test_scheduler_call_outside_a_conversation_fails(name: str, arguments: dict[str, object]) -> None:
    """A scheduler call made where scheduling cannot run is a failed call that says why."""
    result = await _call(name, arguments)

    assert result.status == "failed"
    assert result.failure_text == "Scheduler tool is unavailable in this context."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "operation", "arguments", "error"),
    [
        (
            "scheduler",
            "schedule_task",
            {"action": "create", "message": "next message", "new_thread": False, "delay_seconds": 60},
            SchedulingError("Failed to schedule: schedule is not valid"),
        ),
        (
            "scheduler",
            "edit_scheduled_task",
            {"action": "edit", "task_id": "task123", "message": "check deployment"},
            SchedulingError("Failed to edit task `task123`."),
        ),
        (
            "scheduler",
            "list_scheduled_tasks",
            {"action": "list"},
            SchedulingError("Unable to retrieve scheduled tasks."),
        ),
        (
            "scheduler",
            "cancel_scheduled_task",
            {"action": "cancel", "task_id": "task123"},
            ScheduledTaskNotFoundError("task123"),
        ),
    ],
)
async def test_scheduler_operation_failure_is_a_failed_call_with_its_reason(
    name: str,
    operation: str,
    arguments: dict[str, object],
    error: SchedulingError,
) -> None:
    """A scheduling operation that did not happen fails the call with the operation's reason as its text."""
    config = _general_config()
    with (
        patch(f"mindroom.custom_tools.scheduler.{operation}", new=AsyncMock(side_effect=error)),
        tool_runtime_context(_make_context(config)),
    ):
        result = await _call(name, arguments)

    assert result.status == "failed"
    assert result.failure_text == str(error)


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "arguments"), _NEEDS_ROOM)
async def test_creating_or_editing_a_schedule_without_a_room_fails(name: str, arguments: dict[str, object]) -> None:
    """Creating or editing a schedule needs the conversation's room."""
    config = _general_config()

    with tool_runtime_context(replace(_make_context(config), room=None)):
        result = await _call(name, arguments)

    assert (result.status, result.failure_text) == ("failed", "Scheduler tool is unavailable in this context.")


@pytest.mark.asyncio
async def test_listing_schedules_needs_no_room() -> None:
    """Listing schedules needs only the conversation's context, not its room."""
    config = _general_config()

    with (
        patch("mindroom.custom_tools.scheduler.list_scheduled_tasks", new=AsyncMock(return_value="listed")),
        tool_runtime_context(replace(_make_context(config), room=None)),
    ):
        result = await _call("scheduler", {"action": "list"})

    assert (result.status, result.value) == ("ok", "listed")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "arguments"),
    [
        ("schedule_task", {"action": "create", "message": "ping", "new_thread": False, "delay_seconds": True}),
        (
            "schedule_task",
            {"action": "create", "message": "ping", "new_thread": False, "delay_seconds": 60, "history_limit": True},
        ),
        ("edit_scheduled_task", {"action": "edit", "task_id": "task123", "delay_seconds": True}),
        ("edit_scheduled_task", {"action": "edit", "task_id": "task123", "history_limit": True}),
    ],
)
async def test_scheduler_tool_rejects_booleans_for_integer_parameters(
    operation: str,
    arguments: dict[str, object],
) -> None:
    """The offered scheduler tool rejects booleans for integer parameters instead of coercing True to 1."""
    config = _general_config()
    with (
        patch(f"mindroom.custom_tools.scheduler.{operation}", new=AsyncMock()) as backend,
        tool_runtime_context(_make_context(config)),
    ):
        result = await _call("scheduler", arguments)

    assert result.status == "failed"
    assert "Input should be a valid integer" in (result.failure_text or "")
    backend.assert_not_awaited()


@pytest.mark.parametrize("gated_tool", ["thread_model", "code_mode"])
def test_scheduled_call_helpers_hidden_without_schedulable_gated_tools(
    monkeypatch: pytest.MonkeyPatch,
    gated_tool: str,
) -> None:
    """Agents with no schedulable approval-gated tools hide schedule_tool_call and run_scheduled_call."""
    config = _bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General Agent",
                    tools=["scheduler", "calculator", gated_tool],
                    delegate_to=["helper"],
                    include_default_tools=False,
                ),
                "helper": AgentConfig(display_name="Helper Agent"),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
            # The only policy-gated tool cannot run through the scheduler.
            tool_approval=ToolApprovalConfig(
                rules=[ApprovalRuleConfig(match=gated_tool, action="require_approval")],
            ),
        ),
    )

    build = _build_agent(config, monkeypatch)

    assert build.spec.functions[gated_tool].gate is ToolGate.POLICY
    assert "scheduler" in build.spec.functions
    assert "schedule_tool_call" not in build.spec.functions
    assert "run_scheduled_call" not in build.spec.functions
    assert all(mw.__name__ != "bind_live_functions" for mw in build.tool_policy)


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_include", [False, True], ids=["pruned", "forced-visible"])
async def test_hidden_gated_tool_cannot_be_scheduled(
    monkeypatch: pytest.MonkeyPatch,
    *,
    explicit_include: bool,
) -> None:
    """A nested-only gated function cannot add scheduler helpers or be scheduled if the helper stays visible."""
    config = _bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General Agent",
                    tools=[
                        {"scheduler": {"include_tools": ["schedule_tool_call"]}} if explicit_include else "scheduler",
                        {"calculator": {"defer": "code_mode"}},
                    ],
                    include_default_tools=False,
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
            tool_approval=ToolApprovalConfig(
                rules=[ApprovalRuleConfig(match="calculate", action="require_approval")],
            ),
        ),
    )
    build = _build_agent(config, monkeypatch)

    assert build.spec.functions["calculate"].gate is not None
    schedule = build.spec.model_functions.get("schedule_tool_call")
    if not explicit_include:
        assert schedule is None
        return
    assert schedule is not None
    with tool_runtime_context(_make_context(config)):
        result = await run_tool_call(
            schedule,
            {
                "tool_name": "calculate",
                "arguments_json": '{"action": "add", "a": 2, "b": 3}',
                "execute_at": "2030-01-02T09:00:00+00:00",
                "description": "Add two and three",
            },
            ToolCallContext(run_id="run", session_id="session", call_id="call-1", user_id=None),
            middleware=build.tool_policy,
        )
    assert result.status == "failed"
    assert "`calculate` is not one of this agent's tools" in (result.failure_text or "")


@pytest.mark.asyncio
async def test_hidden_scheduler_cannot_request_approval_without_a_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a CLI shell, Monty gets ordinary schedules, not pre-approval that it cannot spend."""
    paths = test_runtime_paths(tmp_path)
    paths = replace(
        paths,
        process_env={
            **paths.process_env,
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
        },
    )
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General Agent",
                    tools=[
                        "code_mode",
                        {"scheduler": {"defer": "code_mode"}},
                        "calculator",
                        {"sleep": {"defer": "code_mode"}},
                        {"python_sandbox": {"defer": "code_mode"}},
                    ],
                    include_default_tools=False,
                    worker_tools=["calculator", "python_sandbox"],
                    worker_scope="user_agent",
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
            tool_approval=ToolApprovalConfig(
                rules=[ApprovalRuleConfig(match=name, action="require_approval") for name in ("calculate", "sleep")],
            ),
        ),
        paths,
    )
    config.background_tool_jobs.enabled = False
    build = _build_agent(config, monkeypatch)
    assert build.spec.model_functions["calculate"].gate is ToolGate.POLICY
    assert build.spec.functions["sleep"].gate is ToolGate.POLICY
    assert "scheduler" in build.spec.functions
    assert {"schedule_tool_call", "run_scheduled_call"}.isdisjoint(build.spec.functions)
    assert all(mw.__name__ != "bind_live_functions" for mw in build.tool_policy)
    role = build.prompt.role or ""
    assert "Local tools (primary MindRoom runtime): `code_mode`, `scheduler`." in role
    assert "Worker-routed tools: `calculator`." in role

    # Even invoking a stale helper with the current run's policy cannot post an approval card.
    with (
        tool_runtime_context(_make_context(config)),
        patch("mindroom.custom_tools.scheduler.schedule_approved_tool_call", new=AsyncMock()) as backend,
    ):
        result = await run_tool_call(
            toolkit_offers(SchedulerTools(), "schedule_tool_call"),
            {
                "tool_name": "calculate",
                "arguments_json": '{"action": "add", "a": 2, "b": 3}',
                "execute_at": "2030-01-02T09:00:00+00:00",
                "description": "Add two and three",
            },
            ToolCallContext(run_id="run", session_id="session", call_id="call-1", user_id=None),
            middleware=build.tool_policy,
        )
    assert result.status == "failed"
    assert "`calculate` is not one of this agent's tools" in (result.failure_text or "")
    backend.assert_not_awaited()


@pytest.mark.asyncio
async def test_hidden_scheduler_schedules_in_monty_and_runs_through_the_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Monty schedules a visible target but not a hidden one; a later shell call spends the approval."""
    pytest.importorskip("pydantic_monty")
    runtime = _helper_runtime(tmp_path, running_api)
    runtime = replace(runtime, room=nio.MatrixRoom(runtime.room_id, runtime.requester_id))
    config = runtime.config
    config.agents["helper"].tools = [
        "shell",
        "code_mode",
        {"scheduler": {"defer": "code_mode"}},
        "calculator",
        {"sleep": {"defer": "code_mode"}},
    ]
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match=name, action="require_approval") for name in ("calculate", "sleep")],
    )
    config.background_tool_jobs.enabled = False
    code = """\
assert sorted([row['name'] for row in describe_tool('scheduler')]) == ['schedule_tool_call', 'scheduler']
schedule = 'scheduler.schedule_tool_call'
when = '2030-01-02T09:00:00+00:00'
try:
    tool(schedule, tool_name='sleep', arguments_json='{"seconds": 10}', execute_at=when, description='Sleep')
except RuntimeError:
    pass  # Code Mode masks the inner failure; the test checks what reached the approval backend.
else:
    assert False, 'a nested-only target must not be schedulable'
tool(schedule, tool_name='calculate', arguments_json='{"action": "add", "a": 2, "b": 3}',
     execute_at=when, description='Add two and three')
"""
    provider = ScriptedProvider(steps=[[("code_mode", {"code": code})], "scheduled"])
    provider.install(monkeypatch)
    with patch(
        "mindroom.custom_tools.scheduler.schedule_approved_tool_call",
        new=AsyncMock(return_value="Scheduled"),
    ) as backend:
        assert "scheduled" in await _respond(runtime)

    assert {"scheduler", "schedule_tool_call", "run_scheduled_call", "sleep"}.isdisjoint(
        offered_tools(provider.requests[0]),
    )
    assert "Result: Scheduled" in _tool_outputs(provider)[0]
    backend.assert_awaited_once()
    scheduled = backend.await_args.kwargs
    assert scheduled["tool_name"] == "calculate"
    thread_id = runtime.resolved_thread_id
    assert thread_id is not None
    stored = ScheduledCall(
        task_id="task-1",
        room_id=runtime.room_id,
        thread_id=thread_id,
        requester_id=runtime.requester_id,
        agent_name=runtime.agent_name,
        toolkit_name=scheduled["call"].toolkit_name,
        tool_name=scheduled["tool_name"],
        arguments_json=json.dumps(scheduled["arguments"]),
        execute_at_ns=0,
        approved_scope=EXACT_ARGUMENTS,
    )
    store = AsyncMock(spec=ApprovalManager)
    store.scheduled_call.return_value = stored
    store.claim_scheduled_call.return_value = ScheduledCallClaim(
        toolkit_name=stored.toolkit_name,
        tool_name=stored.tool_name,
        arguments_json=stored.arguments_json,
        provenance={},
    )
    command = (
        "mindroom-agent python -c 'import json; "
        'json.loads(tool("scheduler.run_scheduled_call", task_id="task-1"))["result"]'
        "'"
    )
    provider.steps = [[("run_shell_command", {"args": command})], "ran"]
    with patch("mindroom.approval.manager.get_approval_store", return_value=store):
        assert "ran" in await _respond(runtime)

    assert _tool_outputs(provider, request=len(provider.requests) - 1)[-1] == "5.0"
    store.record_scheduled_call_outcome.assert_awaited_once_with("task-1", "completed")


@pytest.mark.asyncio
@pytest.mark.parametrize("defer", [True, "code_mode"], ids=["deferred", "code-mode-only"])
async def test_minimal_cli_schedules_a_live_target_through_a_deferred_scheduler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    defer: ToolDeferMode,
) -> None:
    """A scheduler materialized on demand sees the eager tools of its minimal turn."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime = replace(runtime, room=nio.MatrixRoom(runtime.room_id, runtime.requester_id))
    config = runtime.config
    config.agents["helper"].tools = ["shell", "calculator", {"scheduler": {"defer": defer}}]
    config.tool_approval = ToolApprovalConfig(rules=[ApprovalRuleConfig(match="calculate", action="require_approval")])
    arguments = {"action": "add", "a": 2, "b": 3}
    command = _call_and_wait(
        "00000000-0000-4000-8000-000000000001",
        "scheduler",
        "schedule_tool_call",
        {
            "tool_name": "calculate",
            "arguments_json": json.dumps(arguments),
            "execute_at": "2030-01-02T09:00:00+00:00",
            "description": "Add two and three",
        },
    )
    provider = ScriptedProvider(steps=[[("bash", {"command": command})], "scheduled"])
    provider.install(monkeypatch)
    with patch(
        "mindroom.custom_tools.scheduler.schedule_approved_tool_call",
        new=AsyncMock(return_value="Scheduled with approval"),
    ) as backend:
        assert "scheduled" in await _respond(runtime, agent_mode="minimal")

    output = _tool_outputs(provider)[0]
    assert "Scheduled with approval" in output, output
    backend.assert_awaited_once()
    assert backend.await_args.kwargs["call"].function.name == "calculate"
    assert backend.await_args.kwargs["arguments"] == arguments


def test_scheduled_call_helpers_included_when_agent_has_policy_gated_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent with a schedulable policy-gated tool automatically gets schedule_tool_call and run_scheduled_call."""
    config = _bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General Agent",
                    tools=["scheduler", "calculator"],
                    include_default_tools=False,
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
            tool_approval=ToolApprovalConfig(
                rules=[ApprovalRuleConfig(match="calculate", action="require_approval")],
            ),
        ),
    )

    build = _build_agent(config, monkeypatch)

    assert {"scheduler", "schedule_tool_call", "run_scheduled_call"} <= set(build.spec.functions)
    assert any(mw.__name__ == "bind_live_functions" for mw in build.tool_policy)


def test_scheduled_call_helpers_included_for_confirm_gated_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent with a ToolGate.CONFIRM tool (like self_config) keeps schedule_tool_call and run_scheduled_call."""
    config = _bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General Agent",
                    tools=["scheduler"],
                    allow_self_config=True,
                    include_default_tools=False,
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
    )

    build = _build_agent(config, monkeypatch)

    assert {"scheduler", "schedule_tool_call", "run_scheduled_call"} <= set(build.spec.functions)


def test_scheduled_call_helpers_included_for_deferred_gated_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """An approval-gated deferred toolkit still enables schedule_tool_call and run_scheduled_call."""
    config = _bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General Agent",
                    tools=["scheduler", {"calculator": {"defer": True}}],
                    include_default_tools=False,
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
            tool_approval=ToolApprovalConfig(
                rules=[ApprovalRuleConfig(match="calculate", action="require_approval")],
            ),
        ),
    )

    build = _build_agent(config, monkeypatch)

    assert {"scheduler", "schedule_tool_call", "run_scheduled_call"} <= set(build.spec.functions)


def test_scheduled_call_helpers_included_when_explicitly_requested_via_include_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit include_tools keeps scheduled-call helpers even when no other tool is approval-gated."""
    config = _bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General Agent",
                    tools=[{"scheduler": {"include_tools": ["scheduler", "schedule_tool_call"]}}],
                    include_default_tools=False,
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
    )

    build = _build_agent(config, monkeypatch)

    assert "scheduler" in build.spec.functions
    assert "schedule_tool_call" in build.spec.functions
    assert "run_scheduled_call" not in build.spec.functions
    assert any(mw.__name__ == "bind_live_functions" for mw in build.tool_policy)


@pytest.mark.asyncio
async def test_scheduled_call_helpers_in_minimal_mode_respect_cli_deferred_gated_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In minimal mode, CLI-deferred scheduler omits helpers without gated tools and keeps them with a CLI-deferred gated tool."""
    ungated_config = _bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General Agent",
                    tools=[{"scheduler": {"defer": True}}, {"calculator": {"defer": True}}],
                    include_default_tools=False,
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
    )
    ungated_build = _build_agent(ungated_config, monkeypatch, agent_mode="minimal")
    ungated_scheduler = next(d for d in ungated_build.surface.deferred if d.name == "scheduler")
    ungated_adapted = await ungated_scheduler.materialize()
    assert [f.name for f in ungated_adapted.functions] == ["scheduler"]

    gated_config = _bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General Agent",
                    tools=[{"scheduler": {"defer": True}}, {"calculator": {"defer": True}}],
                    include_default_tools=False,
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
            tool_approval=ToolApprovalConfig(
                rules=[ApprovalRuleConfig(match="calculate", action="require_approval")],
            ),
        ),
    )
    gated_build = _build_agent(gated_config, monkeypatch, agent_mode="minimal")
    gated_scheduler = next(d for d in gated_build.surface.deferred if d.name == "scheduler")
    gated_adapted = await gated_scheduler.materialize()
    assert {f.name for f in gated_adapted.functions} == {"scheduler", "schedule_tool_call", "run_scheduled_call"}


def test_explicit_include_tools_in_saved_settings_keeps_scheduled_call_helper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saved dashboard `include_tools` on `scheduler` is honored when pruning scheduled-call helpers."""
    from mindroom.credentials.manager import get_runtime_credentials_manager  # noqa: PLC0415

    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General Agent",
                    tools=["scheduler"],
                    include_default_tools=False,
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        runtime_paths,
    )
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "scheduler",
        {"include_tools": ["scheduler", "run_scheduled_call"]},
    )

    build = _build_agent(config, monkeypatch)

    assert "scheduler" in build.spec.functions
    assert "run_scheduled_call" in build.spec.functions
    assert "schedule_tool_call" not in build.spec.functions
    assert any(mw.__name__ == "bind_live_functions" for mw in build.tool_policy)
