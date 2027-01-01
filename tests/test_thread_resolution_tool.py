"""Tests for explicit thread resolution tools."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from nio import (
    JoinedMembersResponse,
    RoomGetEventError,
    RoomGetEventResponse,
    RoomGetStateError,
    RoomGetStateEventError,
    RoomGetStateEventResponse,
    RoomGetStateResponse,
    RoomMember,
    RoomPutStateResponse,
)

import mindroom.tools  # noqa: F401
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.custom_tools.thread_move import ThreadMoveTools
from mindroom.custom_tools.thread_resolution import ThreadResolutionTools
from mindroom.custom_tools.thread_tags import ThreadTagsTools
from mindroom.matrix.event_types import STABLE_POLL_START_TYPE, UNSTABLE_POLL_START_TYPE
from mindroom.matrix.polls import PollAnswer, PollStart, build_poll_start_content
from mindroom.message_target import MessageTarget
from mindroom.reactive_triggers.models import GitHubPRSourceSpec
from mindroom.reactive_triggers.store import ReactiveTriggerStore, reactive_trigger_db_path
from mindroom.scheduling.tasks import CronSchedule, ScheduledWorkflow
from mindroom.thread_tags import (
    RESOLVED_THREAD_TAG,
    SNOOZED_THREAD_TAG,
    THREAD_TAGS_EVENT_TYPE,
    ThreadTagRecord,
    ThreadTagsError,
    ThreadTagsState,
)
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.scheduling_helpers import persist_schedule_writer, scheduled_task_state_event
from tests.trigger_store_helpers import (
    external_room_trigger,
    reactive_room_trigger,
    registered_room_trigger,
    save_external_triggers,
)

if TYPE_CHECKING:
    from pathlib import Path

ROOM_ID = "!room:localhost"
THREAD_ID = "$thread:localhost"
_RESOLVED_AT = datetime(2026, 12, 4, tzinfo=UTC)


def _resolved_content() -> dict[str, object]:
    return {"set_by": "@user:localhost", "set_at": _RESOLVED_AT.isoformat()}


def _resolved_record() -> ThreadTagRecord:
    return ThreadTagRecord(set_by="@user:localhost", set_at=_RESOLVED_AT)


def _context(tmp_path: Path, *, thread_id: str | None = THREAD_ID) -> ToolRuntimeContext:
    config = bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General Agent")}),
        test_runtime_paths(tmp_path),
    )
    return make_test_tool_runtime_context(
        agent_name="general",
        target=MessageTarget.resolve(room_id=ROOM_ID, thread_id=thread_id, reply_to_event_id=None),
        requester_id="@user:localhost",
        client=AsyncMock(),
        config=config,
        runtime_paths=runtime_paths_for(config),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
    )


def test_thread_resolution_tool_registered_and_instantiates(tmp_path: Path) -> None:
    """Explicit resolution should be registered as one room-context capability."""
    context = _context(tmp_path)
    metadata = builtin_tool_registry().entries["thread_resolution"]

    assert metadata.requires_room_context
    assert metadata.function_names == ("thread_resolution",)
    assert metadata.action_scoped_grants == ("thread_resolution",)
    assert isinstance(
        get_tool_by_name("thread_resolution", context.runtime_paths, worker_target=None, tools=builtin_tool_registry()),
        ThreadResolutionTools,
    )


@pytest.mark.asyncio
async def test_thread_resolution_requires_runtime_context() -> None:
    """Tool calls should fail clearly outside Matrix runtime context."""
    payload = json.loads(await ThreadResolutionTools().thread_resolution("resolve"))

    assert payload["status"] == "error"
    assert payload["tool"] == "thread_resolution"
    assert payload["action"] == "resolve"
    assert "context" in payload["message"]


@pytest.mark.asyncio
async def test_thread_resolution_requires_active_thread(tmp_path: Path) -> None:
    """Resolution should never target a room-level conversation."""
    context = _context(tmp_path, thread_id=None)

    with tool_runtime_context(context):
        payload = json.loads(await ThreadResolutionTools().thread_resolution("resolve"))

    assert payload["status"] == "error"
    assert payload["action"] == "resolve"
    assert "active thread" in payload["message"]


@pytest.mark.asyncio
async def test_resolve_thread_sets_lifecycle_tag(tmp_path: Path) -> None:
    """Resolve should write fixed lifecycle state for current canonical thread."""
    context = _context(tmp_path)

    with (
        patch("mindroom.custom_tools.thread_resolution.set_thread_tag", new=AsyncMock()) as mock_set,
        tool_runtime_context(context),
    ):
        payload = json.loads(await ThreadResolutionTools().thread_resolution("resolve"))

    assert payload == {
        "action": "resolve",
        "resolved": True,
        "room_id": ROOM_ID,
        "status": "ok",
        "thread_id": THREAD_ID,
        "tool": "thread_resolution",
    }
    mock_set.assert_awaited_once_with(
        context.client,
        ROOM_ID,
        THREAD_ID,
        RESOLVED_THREAD_TAG,
        set_by=context.requester_id,
    )


_AUTOMATED_ROOT = "$automation-root:localhost"
_ONE_OFF_AT = datetime(2099, 1, 1, tzinfo=UTC)


def _store_resolution_watches(context: ToolRuntimeContext, *, corrupt_reactive: bool) -> None:
    paths = context.runtime_paths
    hook = external_room_trigger("private-webhook-id", ROOM_ID, _AUTOMATED_ROOT)
    silent = hook.target.model_copy(update={"silent": True, "reopen_on_fire": True})
    save_external_triggers(paths, hook.model_copy(update={"target": silent}))
    if corrupt_reactive:
        assert paths.control_state_root is not None
        reactive_trigger_db_path(paths.control_state_root).write_text("not a trigger database", encoding="utf-8")
        return
    ci = reactive_room_trigger("private-ci-id", ROOM_ID, _AUTOMATED_ROOT)
    ci = ci.model_copy(
        update={
            "source": GitHubPRSourceSpec(repo="private/repository", number=739),
            "target": ci.target.model_copy(update={"prompt": "private text", "reopen_on_fire": True}),
        },
    )
    store = ReactiveTriggerStore(paths)
    for record in (
        ci,
        reactive_room_trigger("ordinary", ROOM_ID, _AUTOMATED_ROOT),
        reactive_room_trigger("expired", ROOM_ID, _AUTOMATED_ROOT, expires_at=1.0),
        reactive_room_trigger("disabled", ROOM_ID, _AUTOMATED_ROOT, enabled=False),
        reactive_room_trigger("different_root", ROOM_ID, THREAD_ID, watch_thread=_AUTOMATED_ROOT),
        reactive_room_trigger("different_room", "!different:localhost", _AUTOMATED_ROOT),
        reactive_room_trigger("new_thread", ROOM_ID, None, new_thread=True, watch_thread=_AUTOMATED_ROOT),
        reactive_room_trigger("origin", ROOM_ID, "origin", watch_thread=_AUTOMATED_ROOT),
        registered_room_trigger(
            "private",
            "personal",
            ROOM_ID,
            _AUTOMATED_ROOT,
            owner_user_id=context.requester_id,
            private_room_only=True,
        ),
        registered_room_trigger("ambiguous", "unknown", ROOM_ID, _AUTOMATED_ROOT, owner_user_id=context.requester_id),
    ):
        store.create_trigger(record)


def _resolution_schedule_state() -> RoomGetStateResponse:
    once = ScheduledWorkflow(
        schedule_type="once",
        execute_at=_ONE_OFF_AT,
        room_id=ROOM_ID,
        thread_id=_AUTOMATED_ROOT,
        message="private schedule message",
        description="private schedule description",
        created_by="@user:localhost",
    )
    recurring = once.model_copy(
        update={
            "schedule_type": "cron",
            "cron_schedule": CronSchedule(minute="*/5"),
            "execute_at": None,
            "silent": True,
        },
    )
    events = [
        scheduled_task_state_event(
            task_id,
            {"workflow": workflow.model_dump_json(), "status": status},
            room_id=ROOM_ID,
            **author,
        )
        for task_id, workflow, status, author in (
            ("private-once-id", once, "pending", {}),
            ("private-cron-id", recurring, "pending", {}),
            ("settled", once, "completed", {}),
            ("different_root", once.model_copy(update={"thread_id": THREAD_ID}), "pending", {}),
            ("different_room", once.model_copy(update={"room_id": "!different:localhost"}), "pending", {}),
            ("untrusted", once, "pending", {"sender": "@user:localhost"}),
        )
    ]
    return RoomGetStateResponse(events=events, room_id=ROOM_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["healthy", "schedule_unreadable", "reactive_corrupt", "triggers_off", "triggers_reloaded_off"],
)
async def test_resolve_reports_only_room_safe_configured_automations(tmp_path: Path, scenario: str) -> None:
    """The shared receipt reports only aggregate configuration for the canonical target, even for the owner."""
    reply_id = "$automation-reply:localhost"
    context = _context(tmp_path)
    context.client.room_get_event = AsyncMock(return_value=RoomGetEventError("missing", status_code="M_NOT_FOUND"))
    context = replace(
        context,
        relations=make_relation_lookup(threads={reply_id: _AUTOMATED_ROOT}, client=context.client),
    )
    persist_schedule_writer(context.runtime_paths)
    _store_resolution_watches(context, corrupt_reactive=scenario == "reactive_corrupt")
    if scenario == "triggers_off":
        context.config.triggers.enabled = False
    elif scenario == "triggers_reloaded_off":
        current_config = context.config.model_copy(
            update={"triggers": context.config.triggers.model_copy(update={"enabled": False})},
        )
        context = replace(context, config_provider=lambda: current_config)
    context.client.room_get_state = AsyncMock(
        return_value=RoomGetStateError("read failed")
        if scenario == "schedule_unreadable"
        else _resolution_schedule_state(),
    )

    with (
        patch("mindroom.custom_tools.thread_resolution.set_thread_tag", new=AsyncMock()),
        tool_runtime_context(context),
    ):
        payload = json.loads(await ThreadResolutionTools().thread_resolution("resolve", thread_id=reply_id))

    expected: dict[str, object] = {"note": "Resolving does not cancel these automations."}
    if scenario not in {"triggers_off", "triggers_reloaded_off", "reactive_corrupt"}:
        expected["triggers"] = {"github_pr": {"reopen_on_fire": 1}, "other": {"ordinary": 1, "silent": 1}}
    elif scenario == "reactive_corrupt":
        expected["triggers"] = {"other": {"silent": 1}}
    if scenario != "schedule_unreadable":
        expected["schedules"] = {
            "one_off": {"ordinary": 1},
            "recurring": {"silent": 1},
            "earliest_one_off_at": _ONE_OFF_AT.isoformat(),
        }
    assert payload == {
        "action": "resolve",
        "configured_automations": expected,
        "resolved": True,
        "room_id": ROOM_ID,
        "status": "ok",
        "thread_id": _AUTOMATED_ROOT,
        "tool": "thread_resolution",
    }
    assert context.resolved_thread_ids == {_AUTOMATED_ROOT}
    context.client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_reopen_thread_removes_lifecycle_tag(tmp_path: Path) -> None:
    """Reopen should remove fixed lifecycle state from current canonical thread."""
    context = _context(tmp_path)

    with (
        patch(
            "mindroom.custom_tools.thread_resolution.get_thread_tag_content",
            new=AsyncMock(return_value=_resolved_content()),
        ),
        patch("mindroom.custom_tools.thread_resolution.remove_thread_tag", new=AsyncMock()) as mock_remove,
        tool_runtime_context(context),
    ):
        payload = json.loads(await ThreadResolutionTools().thread_resolution("reopen"))

    assert payload == {
        "action": "reopen",
        "resolved": False,
        "room_id": ROOM_ID,
        "status": "ok",
        "thread_id": THREAD_ID,
        "tool": "thread_resolution",
    }
    mock_remove.assert_awaited_once_with(
        context.client,
        ROOM_ID,
        THREAD_ID,
        RESOLVED_THREAD_TAG,
        requester_user_id=context.requester_id,
        expected_record=_resolved_record(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state_response",
    [
        RoomGetStateEventError("not found", status_code="M_NOT_FOUND"),
        RoomGetStateEventResponse(
            content={},
            event_type=THREAD_TAGS_EVENT_TYPE,
            state_key=f"{THREAD_ID}:{RESOLVED_THREAD_TAG}",
            room_id=ROOM_ID,
        ),
        RoomGetStateEventResponse(
            content={"unexpected": True},
            event_type=THREAD_TAGS_EVENT_TYPE,
            state_key=f"{THREAD_ID}:{RESOLVED_THREAD_TAG}",
            room_id=ROOM_ID,
        ),
    ],
    ids=["missing", "empty", "invalid"],
)
async def test_reopen_already_open_thread_succeeds_idempotently(
    tmp_path: Path,
    state_response: RoomGetStateEventError | RoomGetStateEventResponse,
) -> None:
    """Reopening an already-open thread succeeds as a no-op without writing state events."""
    context = _context(tmp_path)
    context.resolved_thread_ids.add(THREAD_ID)
    context.client.room_get_state_event = AsyncMock(return_value=state_response)

    with (
        patch("mindroom.custom_tools.thread_resolution.remove_thread_tag", new=AsyncMock()) as mock_remove,
        tool_runtime_context(context),
    ):
        payload = json.loads(await ThreadResolutionTools().thread_resolution("reopen"))

    assert payload == {
        "action": "reopen",
        "already_open": True,
        "resolved": False,
        "room_id": ROOM_ID,
        "status": "ok",
        "thread_id": THREAD_ID,
        "tool": "thread_resolution",
    }
    assert THREAD_ID not in context.resolved_thread_ids
    mock_remove.assert_not_awaited()
    context.client.room_get_state.assert_not_awaited()
    context.client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_then_reopen_twice_is_idempotent(tmp_path: Path) -> None:
    """Resolve -> reopen -> reopen removes the tag once and treats the second reopen as a no-op."""
    context = _context(tmp_path)
    context.client.user_id = "@mindroom_general:localhost"
    context.client.joined_members = AsyncMock(
        return_value=JoinedMembersResponse(
            members=[
                RoomMember("@mindroom_general:localhost", "General", None),
                RoomMember(context.requester_id, "User", None),
            ],
            room_id=ROOM_ID,
        ),
    )
    tag_state: dict[str, dict[str, object]] = {}

    async def get_state_event(
        room_id: str,
        event_type: str,
        state_key: str = "",
    ) -> RoomGetStateEventResponse | RoomGetStateEventError:
        if event_type == "m.room.power_levels":
            return RoomGetStateEventResponse(
                content={"users": {"@mindroom_general:localhost": 50, context.requester_id: 50}, "state_default": 50},
                event_type=event_type,
                state_key=state_key,
                room_id=room_id,
            )
        if state_key not in tag_state:
            return RoomGetStateEventError("not found", status_code="M_NOT_FOUND")
        return RoomGetStateEventResponse(
            content=tag_state[state_key],
            event_type=event_type,
            state_key=state_key,
            room_id=room_id,
        )

    async def put_state(
        room_id: str,
        event_type: str,
        content: dict[str, object],
        state_key: str = "",
    ) -> RoomPutStateResponse:
        assert event_type == THREAD_TAGS_EVENT_TYPE
        tag_state[state_key] = content
        return RoomPutStateResponse(event_id=f"$state-{len(tag_state)}", room_id=room_id)

    async def get_state(room_id: str) -> RoomGetStateResponse:
        events = [
            {"type": THREAD_TAGS_EVENT_TYPE, "state_key": key, "content": content} for key, content in tag_state.items()
        ]
        return RoomGetStateResponse(events=events, room_id=room_id)

    context.client.room_get_state_event = AsyncMock(side_effect=get_state_event)
    context.client.room_put_state = AsyncMock(side_effect=put_state)
    context.client.room_get_state = AsyncMock(side_effect=get_state)
    tool = ThreadResolutionTools()

    with tool_runtime_context(context):
        resolved = json.loads(await tool.thread_resolution("resolve"))
        first_reopen = json.loads(await tool.thread_resolution("reopen"))
        second_reopen = json.loads(await tool.thread_resolution("reopen"))

    assert resolved["status"] == "ok"
    assert resolved["resolved"] is True
    assert first_reopen == {
        "action": "reopen",
        "resolved": False,
        "room_id": ROOM_ID,
        "status": "ok",
        "thread_id": THREAD_ID,
        "tool": "thread_resolution",
    }
    assert second_reopen == {
        "action": "reopen",
        "already_open": True,
        "resolved": False,
        "room_id": ROOM_ID,
        "status": "ok",
        "thread_id": THREAD_ID,
        "tool": "thread_resolution",
    }
    assert context.client.room_put_state.await_count == 2


@pytest.mark.asyncio
async def test_reopen_thread_surfaces_read_errors(tmp_path: Path) -> None:
    """State read failures on reopen stay structured errors instead of treating the thread as open."""
    context = _context(tmp_path)

    with (
        patch(
            "mindroom.custom_tools.thread_resolution.get_thread_tag_content",
            new=AsyncMock(side_effect=ThreadTagsError("read failed")),
        ),
        patch("mindroom.custom_tools.thread_resolution.remove_thread_tag", new=AsyncMock()) as mock_remove,
        tool_runtime_context(context),
    ):
        payload = json.loads(await ThreadResolutionTools().thread_resolution("reopen"))

    assert payload["status"] == "error"
    assert payload["action"] == "reopen"
    assert payload["thread_id"] == THREAD_ID
    assert payload["message"] == "read failed"
    mock_remove.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("reopen", [False, True])
@pytest.mark.parametrize("active_thread_id", [THREAD_ID, None])
@pytest.mark.parametrize("target_id", ["$other-root:localhost", "$other-reply:localhost"])
async def test_thread_resolution_targets_explicit_thread(
    tmp_path: Path,
    reopen: bool,
    active_thread_id: str | None,
    target_id: str,
) -> None:
    """An explicit root or reply must mutate its canonical thread, even from the room timeline."""
    context = _context(tmp_path, thread_id=active_thread_id)
    context.client.room_get_event = AsyncMock(return_value=RoomGetEventError("missing", status_code="M_NOT_FOUND"))
    context = replace(
        context,
        relations=make_relation_lookup(
            threads={
                "$other-root:localhost": "$other-root:localhost",
                "$other-reply:localhost": "$other-root:localhost",
            },
            client=context.client,
        ),
    )
    tool = ThreadResolutionTools()
    action: Literal["reopen", "resolve"] = "reopen" if reopen else "resolve"
    dependency = "remove_thread_tag" if reopen else "set_thread_tag"
    requester_kwarg = "requester_user_id" if reopen else "set_by"

    with (
        patch(
            "mindroom.custom_tools.thread_resolution.get_thread_tag_content",
            new=AsyncMock(return_value=_resolved_content()),
        ),
        patch(f"mindroom.custom_tools.thread_resolution.{dependency}", new=AsyncMock()) as mock_write,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_resolution(action, thread_id=target_id))

    assert payload["status"] == "ok"
    assert payload["thread_id"] == "$other-root:localhost"
    assert payload["room_id"] == ROOM_ID
    assert payload["resolved"] is not reopen
    expected_kwargs: dict[str, object] = {requester_kwarg: context.requester_id}
    if reopen:
        expected_kwargs["expected_record"] = _resolved_record()
    mock_write.assert_awaited_once_with(
        context.client,
        ROOM_ID,
        "$other-root:localhost",
        RESOLVED_THREAD_TAG,
        **expected_kwargs,
    )
    context.client.room_get_event.assert_awaited_once_with(ROOM_ID, target_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("reopen", [False, True])
@pytest.mark.parametrize("target_id", ["", "   ", "$missing-or-other-room:localhost"])
async def test_thread_resolution_rejects_unresolved_explicit_target(
    tmp_path: Path,
    reopen: bool,
    target_id: str,
) -> None:
    """An invalid explicit target must fail without changing the active thread."""
    context = _context(tmp_path)
    context.client.room_get_event = AsyncMock(return_value=RoomGetEventError("missing", status_code="M_NOT_FOUND"))
    context = replace(context, relations=make_relation_lookup(client=context.client))
    tool = ThreadResolutionTools()
    action: Literal["reopen", "resolve"] = "reopen" if reopen else "resolve"

    with (
        patch("mindroom.custom_tools.thread_resolution.set_thread_tag", new=AsyncMock()) as mock_set,
        patch("mindroom.custom_tools.thread_resolution.remove_thread_tag", new=AsyncMock()) as mock_remove,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_resolution(action, thread_id=target_id))

    assert payload["status"] == "error"
    assert payload["action"] == action
    assert payload["thread_id"] == target_id
    assert "canonical thread root" in payload["message"]
    mock_set.assert_not_awaited()
    mock_remove.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("reopen", [False, True])
async def test_thread_resolution_returns_error_when_target_lookup_raises(tmp_path: Path, reopen: bool) -> None:
    """Lookup failures must return a structured error without changing lifecycle state."""
    context = _context(tmp_path)
    tool = ThreadResolutionTools()
    action: Literal["reopen", "resolve"] = "reopen" if reopen else "resolve"

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.resolve_thread_root_event_id",
            new=AsyncMock(side_effect=RuntimeError("lookup failed")),
        ),
        patch("mindroom.custom_tools.thread_resolution.set_thread_tag", new=AsyncMock()) as mock_set,
        patch("mindroom.custom_tools.thread_resolution.remove_thread_tag", new=AsyncMock()) as mock_remove,
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_resolution(action, thread_id="$other-root:localhost"))

    assert payload["status"] == "error"
    assert payload["action"] == action
    assert payload["thread_id"] == "$other-root:localhost"
    assert "canonical thread root" in payload["message"]
    mock_set.assert_not_awaited()
    mock_remove.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dependency", "action"),
    [
        ("set_thread_tag", "resolve"),
        ("remove_thread_tag", "reopen"),
    ],
)
async def test_thread_resolution_surfaces_state_errors(
    tmp_path: Path,
    dependency: str,
    action: Literal["resolve", "reopen"],
) -> None:
    """Low-level permission and state errors should remain structured."""
    context = _context(tmp_path)
    tool = ThreadResolutionTools()

    with (
        patch(
            "mindroom.custom_tools.thread_resolution.get_thread_tag_content",
            new=AsyncMock(return_value=_resolved_content()),
        ),
        patch(
            f"mindroom.custom_tools.thread_resolution.{dependency}",
            new=AsyncMock(side_effect=ThreadTagsError("state failed")),
        ),
        tool_runtime_context(context),
    ):
        payload = json.loads(await tool.thread_resolution(action))

    assert payload["status"] == "error"
    assert payload["action"] == action
    assert payload["thread_id"] == THREAD_ID
    assert payload["message"] == "state failed"


def _state_with(*tags: str) -> MagicMock:
    state = MagicMock()
    state.tags = dict.fromkeys(tags, MagicMock())
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize("remove_fails", [False, True])
async def test_resolve_thread_removes_an_existing_snooze(tmp_path: Path, remove_fails: bool) -> None:
    """Resolving a snoozed thread ends its snooze, and a failed cleanup does not fail the resolve."""
    orchestrator = MagicMock()
    context = replace(_context(tmp_path), orchestrator=orchestrator)
    remove = AsyncMock(side_effect=ThreadTagsError("nope") if remove_fails else None)

    with (
        patch(
            "mindroom.custom_tools.thread_resolution.set_thread_tag",
            new=AsyncMock(return_value=_state_with(RESOLVED_THREAD_TAG, SNOOZED_THREAD_TAG)),
        ),
        patch("mindroom.custom_tools.thread_resolution.remove_thread_tag", new=remove),
        tool_runtime_context(context),
    ):
        payload = json.loads(await ThreadResolutionTools().thread_resolution("resolve"))

    assert payload["status"] == "ok"
    remove.assert_awaited_once_with(
        context.client,
        ROOM_ID,
        THREAD_ID,
        SNOOZED_THREAD_TAG,
        requester_user_id=context.requester_id,
    )
    if remove_fails:
        orchestrator.thread_snooze.unsnoozed.assert_not_called()
    else:
        orchestrator.thread_snooze.unsnoozed.assert_called_once_with(ROOM_ID, THREAD_ID)


@pytest.mark.asyncio
async def test_resolve_thread_keeps_a_snooze_set_again_meanwhile(tmp_path: Path) -> None:
    """A snooze written again while the resolve removes the old one stays indexed, so it still wakes."""
    orchestrator = MagicMock()
    context = replace(_context(tmp_path), orchestrator=orchestrator)

    with (
        patch(
            "mindroom.custom_tools.thread_resolution.set_thread_tag",
            new=AsyncMock(return_value=_state_with(RESOLVED_THREAD_TAG, SNOOZED_THREAD_TAG)),
        ),
        patch(
            "mindroom.custom_tools.thread_resolution.remove_thread_tag",
            new=AsyncMock(return_value=_state_with(RESOLVED_THREAD_TAG, SNOOZED_THREAD_TAG)),
        ),
        tool_runtime_context(context),
    ):
        payload = json.loads(await ThreadResolutionTools().thread_resolution("resolve"))

    assert payload["status"] == "ok"
    orchestrator.thread_snooze.unsnoozed.assert_not_called()


@pytest.mark.asyncio
async def test_reopen_thread_reports_a_resolve_written_again_meanwhile(tmp_path: Path) -> None:
    """Reopen reports the state its removal left, which a concurrent resolve can keep resolved."""
    context = _context(tmp_path)

    with (
        patch(
            "mindroom.custom_tools.thread_resolution.get_thread_tag_content",
            new=AsyncMock(return_value=_resolved_content()),
        ),
        patch(
            "mindroom.custom_tools.thread_resolution.remove_thread_tag",
            new=AsyncMock(return_value=_state_with(RESOLVED_THREAD_TAG)),
        ),
        tool_runtime_context(context),
    ):
        payload = json.loads(await ThreadResolutionTools().thread_resolution("reopen"))

    assert payload["status"] == "ok"
    assert payload["resolved"] is True


@pytest.mark.asyncio
async def test_resolve_thread_leaves_other_state_alone(tmp_path: Path) -> None:
    """Without a snooze, resolving removes nothing."""
    context = _context(tmp_path)

    with (
        patch(
            "mindroom.custom_tools.thread_resolution.set_thread_tag",
            new=AsyncMock(return_value=_state_with(RESOLVED_THREAD_TAG)),
        ),
        patch("mindroom.custom_tools.thread_resolution.remove_thread_tag", new=AsyncMock()) as mock_remove,
        tool_runtime_context(context),
    ):
        await ThreadResolutionTools().thread_resolution("resolve")

    mock_remove.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", ["m.room.message", STABLE_POLL_START_TYPE, UNSTABLE_POLL_START_TYPE])
async def test_standalone_root_can_be_resolved_and_tagged(tmp_path: Path, event_type: str) -> None:
    """Relation-free messages and polls can be resolved or tagged without replies."""
    standalone_id = "$standalone:localhost"
    state_event_id = "$topic:localhost"
    encrypted_id = "$undecrypted:localhost"
    content = (
        {"msgtype": "m.text", "body": "hi"}
        if event_type == "m.room.message"
        else build_poll_start_content(
            PollStart("Lunch?", (PollAnswer("a", "Pizza"), PollAnswer("b", "Tacos")), event_type=event_type),
        )
    )
    events = {
        standalone_id: {
            "event_id": standalone_id,
            "type": event_type,
            "content": content,
        },
        state_event_id: {
            "event_id": state_event_id,
            "type": "m.room.topic",
            "state_key": "",
            "content": {"topic": "ops"},
        },
        encrypted_id: {
            "event_id": encrypted_id,
            "type": "m.room.encrypted",
            "content": {
                "algorithm": "m.megolm.v1.aes-sha2",
                "ciphertext": "opaque",
                "device_id": "TEST",
                "sender_key": "test-key",
                "session_id": "test-session",
            },
        },
    }

    async def get_event(_room_id: str, event_id: str) -> RoomGetEventResponse | RoomGetEventError:
        if event_id not in events:
            return RoomGetEventError("missing", status_code="M_NOT_FOUND")
        return RoomGetEventResponse.from_dict({"sender": "@user:localhost", "origin_server_ts": 1, **events[event_id]})

    context = _context(tmp_path, thread_id=None)
    context.client.room_get_event = AsyncMock(side_effect=get_event)
    context.client.room_get_state = AsyncMock(return_value=RoomGetStateResponse([], context.room_id))
    context = replace(context, relations=make_relation_lookup(client=context.client))

    with (
        patch("mindroom.custom_tools.thread_resolution.set_thread_tag", new=AsyncMock()) as mock_resolve_set,
        patch(
            "mindroom.custom_tools.thread_tags.set_thread_tag",
            new=AsyncMock(
                return_value=ThreadTagsState(
                    room_id=ROOM_ID,
                    thread_root_id=standalone_id,
                    tags={"ops": ThreadTagRecord(set_by="@user:localhost", set_at=datetime.now(UTC))},
                ),
            ),
        ) as mock_tag_set,
        tool_runtime_context(context),
    ):
        resolved = json.loads(await ThreadResolutionTools().thread_resolution("resolve", thread_id=standalone_id))
        tagged = json.loads(await ThreadTagsTools().thread_tags("tag", tag="ops", thread_id=standalone_id))
        moved = json.loads(await ThreadMoveTools().move_thread(room_id="!dest:localhost", thread_id=standalone_id))
        rejected_state = json.loads(
            await ThreadResolutionTools().thread_resolution("resolve", thread_id=state_event_id),
        )
        rejected_encrypted = json.loads(
            await ThreadResolutionTools().thread_resolution("resolve", thread_id=encrypted_id),
        )

    assert resolved["status"] == "ok"
    assert resolved["thread_id"] == standalone_id
    mock_resolve_set.assert_awaited_once()
    assert tagged["status"] == "ok"
    assert tagged["thread_id"] == standalone_id
    mock_tag_set.assert_awaited_once()
    assert moved["status"] == "error"
    assert "canonical thread root" in moved["message"]
    assert rejected_state["status"] == "error"
    assert "canonical thread root" in rejected_state["message"]
    assert rejected_encrypted["status"] == "error"
    assert "canonical thread root" in rejected_encrypted["message"]


@pytest.mark.asyncio
async def test_thread_resolution_rejects_unsupported_action(tmp_path: Path) -> None:
    """Unsupported action returns a structured error payload."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        payload = json.loads(await ThreadResolutionTools().thread_resolution("bogus"))  # type: ignore[arg-type]

    assert payload["status"] == "error"
    assert payload["tool"] == "thread_resolution"
    assert "action" not in payload
    assert "Unsupported thread_resolution action" in payload["message"]
