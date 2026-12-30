"""Tests for the native matrix_room tool."""

from __future__ import annotations

import json
import tempfile
import time
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, cast
from unittest.mock import ANY, AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import nio
import pytest
from aiohttp import ClientError
from nio.responses import RoomThreadsError
from pydantic import ValidationError

import mindroom.tools  # noqa: F401
from mindroom.active_runs import pause_current_active_run
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.custom_tools.attachment_helpers import resolve_requested_room_id, room_access_allowed
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.matrix_room import MatrixRoomTools
from mindroom.custom_tools.matrix_room_threads import _check_questions, _extra_page_budgets, _RoomWorkflow
from mindroom.custom_tools.room_read_history import read_room_history_window
from mindroom.event_journal import approval_signals
from mindroom.event_journal.approval_signals import PausedReply
from mindroom.interactive_models import InteractivePrompt, interactive_prompt_content
from mindroom.matrix import room_thread_reads
from mindroom.matrix.client_visible_messages import RawRoomEventResponse, ResolvedVisibleMessage, latest_visible_sources
from mindroom.matrix.event_types import BACKGROUND_JOBS_EVENT_TYPE
from mindroom.matrix.room_thread_pages import RoomThreadsPageError
from mindroom.matrix.state import MatrixState
from mindroom.matrix_content_keys import ROOM_THREAD_MODE_EVENT_TYPE, SCHEDULED_TASK_EVENT_TYPES
from mindroom.matrix_filtered_state import AUTHORIZATION_STATE_TYPES
from mindroom.message_target import MessageTarget
from mindroom.reactive_triggers.event_sources import EventSourceAccessDenial, EventSourceRegistry
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from tests.access_schema_support import membership_config, refresh_memberships, with_responder_access
from tests.agent_tool_helpers import toolkit_offers
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.event_source_fakes import FakeEventSource
from tests.matrix_state_helpers import save_matrix_state
from tests.response_runner_helpers import _bot
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    runtime_paths_for,
    serve_media_from_download,
    test_runtime_paths,
)
from tests.scheduling_helpers import persist_schedule_writer
from tests.support.delivery import serve_conversation_reader
from tests.trigger_store_helpers import (
    external_room_trigger,
    reactive_room_trigger,
    registered_room_trigger,
    save_external_triggers,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from contextlib import AbstractContextManager

_NEXT_BATCH_PAGE_TOKEN = "next_batch"  # noqa: S105
_THREAD_PAGE_TOKEN = "tok123"  # noqa: S105


def _shared_room_state(room_id: str, events: Iterable[object] = ()) -> nio.RoomGetStateResponse:
    """A complete state response for an ordinary room with default shared history."""
    return nio.RoomGetStateResponse(
        events=[{"type": "m.room.create", "state_key": "", "content": {}}, *events],
        room_id=room_id,
    )


@pytest.fixture(autouse=True)
def _reset_matrix_room_rate_limit() -> None:
    MatrixRoomTools._recent_actions.clear()


def _make_context(
    *,
    room_id: str = "!room:localhost",
    thread_id: str | None = "$thread:localhost",
) -> ToolRuntimeContext:
    runtime_root = Path(tempfile.mkdtemp())
    config = bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General Agent")}),
        test_runtime_paths(runtime_root),
    )
    client = AsyncMock()
    client.rooms = {}
    client.olm = None
    client.user_id = "@mindroom_general:localhost"
    client.room_get_state = AsyncMock(return_value=_shared_room_state(room_id))
    return make_test_tool_runtime_context(
        agent_name="general",
        target=MessageTarget.resolve(
            room_id=room_id,
            thread_id=thread_id,
            reply_to_event_id=None,
        ),
        requester_id="@user:localhost",
        client=client,
        config=config,
        runtime_paths=runtime_paths_for(config),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        room=None,
    )


def _make_cached_room(room_id: str = "!room:localhost") -> MagicMock:
    room = MagicMock(spec=nio.MatrixRoom)
    room.room_id = room_id
    room.name = "Test Room"
    room.topic = "A test room"
    room.encrypted = False
    room.member_count = 3
    room.join_rule = "invite"
    room.canonical_alias = "#test:localhost"
    room.room_version = "10"
    room.guest_access = "forbidden"
    power_levels = MagicMock()
    power_levels.defaults.ban = 50
    power_levels.defaults.invite = 50
    power_levels.defaults.kick = 50
    power_levels.defaults.redact = 50
    power_levels.defaults.state_default = 0
    power_levels.defaults.events_default = 0
    power_levels.defaults.users_default = 0
    power_levels.get_user_level = MagicMock(return_value=100)
    room.power_levels = power_levels
    return room


# --- Registration ---


def test_matrix_room_tool_registered_and_instantiates() -> None:
    """Matrix room tool should be available from metadata registry."""
    config = bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General Agent")}),
        test_runtime_paths(Path(tempfile.mkdtemp())),
    )
    assert "matrix_room" in builtin_tool_registry()
    assert isinstance(
        get_tool_by_name("matrix_room", runtime_paths_for(config), worker_target=None, tools=builtin_tool_registry()),
        MatrixRoomTools,
    )


def test_matrix_room_schema_exposes_supported_actions() -> None:
    """Agents must receive the allowed actions as a schema enum, not an unrestricted string."""
    function = toolkit_offers(MatrixRoomTools(), "matrix_room")
    assert function.parameters["properties"]["action"]["enum"] == [
        "room_info",
        "members",
        "agents",
        "threads",
        "state",
    ]


def test_matrix_room_schema_exposes_workflow_values() -> None:
    """The workflow filter is a schema enum without a done value."""
    function = toolkit_offers(MatrixRoomTools(), "matrix_room")
    assert function.parameters["properties"]["workflow"]["enum"] == ["needs_you", "working", "later", "all"]


# --- Context required ---


@pytest.mark.asyncio
async def test_matrix_room_requires_runtime_context() -> None:
    """Tool should fail clearly when called without Matrix runtime context."""
    payload = json.loads(await MatrixRoomTools().matrix_room(action="room_info"))
    assert payload["status"] == "error"
    assert payload["tool"] == "matrix_room"
    assert "context" in payload["message"]


# --- Argument validation ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {"action": "delete"},
        {"action": None},
        {"action": "threads", "limit": "many"},
        {"action": "room_info", "room_id": 123},
        {"action": "threads", "include_summaries": "maybe"},
        {"action": "threads", "workflow": "done"},
    ],
)
async def test_matrix_room_rejects_malformed_arguments(kwargs: dict[str, object]) -> None:
    """Arguments that disagree with the signature fail call validation before the tool body runs."""
    entrypoint = toolkit_offers(MatrixRoomTools(), "matrix_room").entrypoint
    ctx = _make_context()

    with tool_runtime_context(ctx), pytest.raises(ValidationError):
        await entrypoint(**kwargs)

    ctx.client.room_get_state_event.assert_not_called()


# --- Authorization ---


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_matrix_room_explicit_room_requires_authorization() -> None:
    """Explicit room targeting should enforce authorization checks."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="room_info", room_id="!other:localhost"))
    assert payload["status"] == "error"
    assert "Not authorized" in payload["message"]


@pytest.mark.asyncio
async def test_matrix_room_explicit_cross_room_members_allowed() -> None:
    """Authorized cross-room member lookups should target the requested room."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    members_resp = MagicMock(spec=nio.JoinedMembersResponse)
    members_resp.members = []
    ctx.client.joined_members = AsyncMock(return_value=members_resp)

    with (
        patch("mindroom.custom_tools.matrix_room.room_access_allowed", return_value=True),
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_room(action="members", room_id="!other:localhost"))

    assert payload["status"] == "ok"
    assert payload["room_id"] == "!other:localhost"
    ctx.client.joined_members.assert_awaited_once_with("!other:localhost")


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize("name", [" Neon-Dev ", "neon-dev"])
async def test_matrix_room_resolves_a_joined_room_by_display_name(name: str) -> None:
    """Both the helper and the tool accept exact and case-insensitive names."""
    ctx = _all_rooms_context()
    shared = "!shared:localhost"
    ctx.client.rooms[shared] = _make_cached_room(shared)
    ctx.client.rooms[shared].display_name = " Neon-Dev "

    assert await resolve_requested_room_id(ctx, name) == (shared, None)
    with tool_runtime_context(ctx):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="room_info", room_id=name))
    assert (payload["status"], payload["room_id"]) == ("ok", shared)


@pytest.mark.asyncio
async def test_current_room_name_does_not_need_a_membership_lookup() -> None:
    """A cached name for the conversation room works without a roster fetch."""
    ctx = _make_context()
    ctx.client.rooms[ctx.room_id] = _make_cached_room(ctx.room_id)

    assert await resolve_requested_room_id(ctx, "Test Room") == (ctx.room_id, None)
    ctx.client.joined_members.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize(
    ("shared_name", "current_name", "expected"),
    [
        ("Other", "Here", "unknown"),
        ("Neon-Dev", "Here", "shared"),
        ("NEON-DEV", "Here", "shared"),
        ("Neon-Dev", "neon-dev", "shared"),
        ("Neon-Dev", "Neon-Dev", "ambiguous"),
        ("NEON-DEV", "neon-dev", "ambiguous"),
    ],
)
async def test_joined_room_name_filters_access_before_disambiguating(
    shared_name: str,
    current_name: str,
    expected: str,
) -> None:
    """Ignore denied rooms, then prefer exact case among the rooms left."""
    ctx = _all_rooms_context()
    ctx.client.rooms["!private:localhost"].display_name = "Neon-Dev"
    ctx.client.rooms["!shared:localhost"].name = shared_name
    current_room = ctx.client.rooms.pop(ctx.room_id)
    current_room.name = current_name
    ctx.client.rooms[ctx.room_id] = current_room  # Put it last so the ambiguity preview must sort.

    outcomes = {
        "shared": ("!shared:localhost", None),
        "unknown": (None, "Unknown room 'Neon-Dev'; pass a room ID, alias, or configured room name."),
        "ambiguous": (
            None,
            "Ambiguous room name 'Neon-Dev'; matches multiple rooms (!room:localhost, !shared:localhost). "
            "Pass a room ID or alias instead.",
        ),
    }
    assert await resolve_requested_room_id(ctx, "Neon-Dev") == outcomes[expected]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize(
    ("unverified_name", "shared_name"),
    [("Neon-Dev", "NEON-DEV"), ("Neon-Dev", "Neon-Dev"), ("neon-dev", "NEON-DEV")],
    ids=["no-folded-fallback", "no-exact-sibling", "no-folded-sibling"],
)
async def test_joined_room_name_fails_closed_on_unverified_matches(unverified_name: str, shared_name: str) -> None:
    """A failed access check invalidates the lookup rather than redirecting it to another room."""
    ctx = _all_rooms_context(failed=TimeoutError("lookup failed"))
    ctx.client.rooms["!shared:localhost"].name = shared_name
    ctx.client.rooms["!failed:localhost"].display_name = unverified_name

    assert await resolve_requested_room_id(ctx, "Neon-Dev") == (
        None,
        "Unknown room 'Neon-Dev'; pass a room ID, alias, or configured room name.",
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(
            nio.JoinedMembersError(message="Too Many Requests", status_code="M_LIMIT_EXCEEDED"),
            id="response",
        ),
        pytest.param(nio.LocalProtocolError("durable sync session is closed"), id="protocol-error"),
    ],
)
async def test_unreadable_exact_room_membership_prevents_name_fallback(
    failure: nio.JoinedMembersError | nio.LocalProtocolError,
) -> None:
    """An unreadable roster is not a confirmed denial and cannot let a differently cased room win."""
    ctx = _all_rooms_context(ops=failure)
    ctx.client.rooms["!ops:localhost"].name = "Ops"
    ctx.client.rooms["!shared:localhost"].name = "OPS"
    assert await resolve_requested_room_id(ctx, "OPS") == ("!shared:localhost", None)
    ctx.client.joined_members.reset_mock()

    assert await resolve_requested_room_id(ctx, "Ops") == (
        None,
        "Unknown room 'Ops'; pass a room ID, alias, or configured room name.",
    )
    ctx.client.joined_members.assert_awaited_once_with("!ops:localhost")


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_pending_reply_membership_prevents_room_name_fallback() -> None:
    """An exact match pending a responder membership refresh cannot redirect a call to another room."""
    ctx = _all_rooms_context(ops=_joined("@user:localhost", _AGENT_ID))
    ops, shared = "!ops:localhost", "!shared:localhost"
    ctx.client.rooms[ops].name = "Ops"
    ctx.client.rooms[shared].name = "OPS"
    config = with_responder_access(ctx.current_config, ctx.agent_name, current_room_members=True)
    observer = AsyncMock()
    observer.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[ops, shared])
    observer.joined_members.side_effect = lambda room_id: (
        nio.JoinedMembersError(message="unavailable") if room_id == ops else _joined(ctx.requester_id)
    )
    await refresh_memberships(ctx.require_agent_reply_memberships(), config, ctx.runtime_paths, observer)

    assert not await room_access_allowed(ctx, ops)
    assert await resolve_requested_room_id(ctx, "OPS") == (shared, None)
    assert await resolve_requested_room_id(ctx, "Ops") == (
        None,
        "Unknown room 'Ops'; pass a room ID, alias, or configured room name.",
    )
    ctx.client.joined_members.assert_awaited_once_with(shared)


@pytest.mark.asyncio
@pytest.mark.parametrize("reference", ["ops", "#ops:localhost", "#directory:localhost", "#gone:localhost"])
async def test_room_references_take_precedence_over_display_names(reference: str) -> None:
    """A configured key or alias wins; an alias error never falls back to display names."""
    ctx = _make_context()
    ctx.client.rooms[ctx.room_id] = _make_cached_room(ctx.room_id)
    ctx.client.rooms[ctx.room_id].display_name = reference
    state = MatrixState()
    state.add_room("ops", room_id="!ops:localhost", alias="#ops:localhost", name="Ops")
    save_matrix_state(state, ctx.runtime_paths)
    ctx.client.room_resolve_alias.return_value = (
        nio.RoomResolveAliasError(message="Room alias not found", status_code="M_NOT_FOUND")
        if reference == "#gone:localhost"
        else nio.RoomResolveAliasResponse(room_alias=reference, room_id="!directory:localhost", servers=[])
    )

    resolved = await resolve_requested_room_id(ctx, reference)
    if reference == "#gone:localhost":
        assert resolved == (None, "Unknown room '#gone:localhost'; pass a room ID, alias, or configured room name.")
    elif reference == "#directory:localhost":
        assert resolved == ("!directory:localhost", None)
    else:
        assert resolved == ("!ops:localhost", None)
        ctx.client.room_resolve_alias.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_unprovisioned_room_key_does_not_fall_back_to_display_name() -> None:
    """A configured room key without a recorded room must not target another joined room."""
    ctx = _all_rooms_context()
    ctx.current_config.agents[ctx.agent_name].rooms = ["ops"]
    shared = "!shared:localhost"
    ctx.client.rooms[shared].name = "Ops"

    assert await resolve_requested_room_id(ctx, "Ops") == (shared, None)
    assert await resolve_requested_room_id(ctx, "ops") == (
        None,
        "Unknown room 'ops'; pass a room ID, alias, or configured room name.",
    )
    ctx.client.joined_members.assert_awaited_once_with(shared)


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_contact_display_name_is_scoped_to_tools_that_allow_it() -> None:
    """Do not reveal contact names to other tools, even when the requester owns the contact."""
    ctx = _all_rooms_context()
    contact_id = "!contact:localhost"
    ctx.client.rooms[contact_id] = _make_cached_room(contact_id)
    ctx.client.rooms[contact_id].display_name = "Contact Room"
    ctx.client.room_messages.return_value = nio.RoomMessagesResponse.from_dict({"chunk": [], "start": "s"}, contact_id)
    record = MagicMock()
    record.party.return_value.owner = ctx.requester_id

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.contact_room",
            side_effect=lambda _config, _paths, room_id, _agent: (record, "a") if room_id == contact_id else None,
        ),
        tool_runtime_context(ctx),
    ):
        assert await resolve_requested_room_id(ctx, "Contact Room") == (
            None,
            "Unknown room 'Contact Room'; pass a room ID, alias, or configured room name.",
        )
        room = json.loads(await MatrixRoomTools().matrix_room(action="room_info", room_id="Contact Room"))
        messages = json.loads(await MatrixMessageTools().matrix_message(action="read", room_id="Contact Room"))

    assert (room["status"], room["room_id"]) == ("ok", contact_id)
    assert (messages["status"], messages["room_id"]) == ("ok", contact_id)


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize("multiple_matches", [False, True])
async def test_contact_turn_cannot_resolve_another_room_by_display_name(multiple_matches: bool) -> None:
    """A contact turn must not use the owner's access to discover any other room IDs."""
    ctx = _all_rooms_context(extra=_joined("@user:localhost", _AGENT_ID))
    ctx.client.rooms["!shared:localhost"].name = "Neon-Dev"
    if multiple_matches:
        ctx.client.rooms["!extra:localhost"].name = "Neon-Dev"
    record = MagicMock()
    record.party.return_value.owner = ctx.requester_id

    with (
        patch(
            "mindroom.custom_tools.attachment_helpers.contact_room",
            side_effect=lambda _config, _paths, room_id, _agent: (record, "a") if room_id == ctx.room_id else None,
        ),
        tool_runtime_context(ctx),
    ):
        error = "Unknown room 'Neon-Dev'; pass a room ID, alias, or configured room name."
        assert await resolve_requested_room_id(ctx, "Neon-Dev", contact_room_ok=True) == (None, error)
        payload = json.loads(await MatrixMessageTools().matrix_message(action="read", room_id="Neon-Dev"))

    assert payload == {"status": "error", "tool": "matrix_message", "message": error}
    ctx.client.joined_members.assert_not_awaited()


# --- Rate limiting ---


@pytest.mark.asyncio
async def test_matrix_room_rate_limit_guardrail() -> None:
    """Tool should block rapid repeated actions in the same room context."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    cached_room = _make_cached_room()
    ctx.client.rooms = {"!room:localhost": cached_room}
    create_resp = MagicMock(spec=nio.RoomGetStateEventResponse)
    create_resp.content = {"creator": "@admin:localhost"}
    ctx.client.room_get_state_event = AsyncMock(return_value=create_resp)

    with (
        patch.object(MatrixRoomTools, "_RATE_LIMIT_MAX_ACTIONS", 1),
        patch.object(MatrixRoomTools, "_RATE_LIMIT_WINDOW_SECONDS", 60.0),
        tool_runtime_context(ctx),
    ):
        first = json.loads(await tool.matrix_room(action="room_info"))
        second = json.loads(await tool.matrix_room(action="room_info"))

    assert first["status"] == "ok"
    assert second["status"] == "error"
    assert "Rate limit exceeded" in second["message"]


# --- room_info ---


@pytest.mark.asyncio
async def test_room_info_happy_path() -> None:
    """room_info should return room metadata from cached state."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    cached_room = _make_cached_room()
    ctx.client.rooms = {"!room:localhost": cached_room}
    create_resp = MagicMock(spec=nio.RoomGetStateEventResponse)
    create_resp.content = {"creator": "@admin:localhost"}
    ctx.client.room_get_state_event = AsyncMock(return_value=create_resp)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="room_info"))

    assert payload["status"] == "ok"
    assert payload["action"] == "room_info"
    assert payload["room_id"] == "!room:localhost"
    assert payload["name"] == "Test Room"
    assert payload["topic"] == "A test room"
    assert payload["member_count"] == 3
    assert payload["encrypted"] is False
    assert payload["join_rule"] == "invite"
    assert payload["canonical_alias"] == "#test:localhost"
    assert payload["creator"] == "@admin:localhost"
    assert payload["power_levels_summary"]["ban"] == 50
    ctx.client.room_get_state_event.assert_awaited_once_with("!room:localhost", "m.room.create")


@pytest.mark.asyncio
async def test_room_info_room_not_found() -> None:
    """room_info should fail gracefully when room is not in client state."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    ctx.client.rooms = {}

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="room_info"))

    assert payload["status"] == "error"
    assert "Room not found" in payload["message"]


@pytest.mark.asyncio
async def test_room_info_creator_fallback_when_state_fails() -> None:
    """room_info should return None creator when m.room.create state event fails."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    cached_room = _make_cached_room()
    ctx.client.rooms = {"!room:localhost": cached_room}
    ctx.client.room_get_state_event = AsyncMock(
        return_value=MagicMock(spec=nio.RoomGetStateEventError),
    )

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="room_info"))

    assert payload["status"] == "ok"
    assert payload["creator"] is None


@pytest.mark.asyncio
async def test_room_info_creator_fallback_when_create_content_malformed() -> None:
    """room_info should ignore malformed m.room.create content instead of crashing."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    cached_room = _make_cached_room()
    ctx.client.rooms = {"!room:localhost": cached_room}
    create_resp = MagicMock(spec=nio.RoomGetStateEventResponse)
    create_resp.content = ["bad-create-content"]
    ctx.client.room_get_state_event = AsyncMock(return_value=create_resp)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="room_info"))

    assert payload["status"] == "ok"
    assert payload["creator"] is None


@pytest.mark.asyncio
async def test_room_info_creator_fallback_when_create_lookup_has_transport_error() -> None:
    """room_info should keep cached metadata when creator lookup has a transport error."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    ctx.client.rooms = {"!room:localhost": _make_cached_room()}
    ctx.client.room_get_state_event = AsyncMock(side_effect=TimeoutError())

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="room_info"))

    assert payload["status"] == "ok"
    assert payload["action"] == "room_info"
    assert payload["room_id"] == "!room:localhost"
    assert payload["name"] == "Test Room"
    assert payload["creator"] is None


# --- members ---


@pytest.mark.asyncio
async def test_members_happy_path() -> None:
    """Members should return joined members with power levels."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    cached_room = _make_cached_room()
    cached_room.power_levels.get_user_level = MagicMock(side_effect=lambda uid: 100 if uid == "@admin:localhost" else 0)
    ctx.client.rooms = {"!room:localhost": cached_room}

    members_resp = MagicMock(spec=nio.JoinedMembersResponse)
    members_resp.members = [
        nio.RoomMember("@admin:localhost", "Admin", "mxc://avatar1"),
        nio.RoomMember("@user:localhost", "User", None),
    ]
    ctx.client.joined_members = AsyncMock(return_value=members_resp)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="members"))

    assert payload["status"] == "ok"
    assert payload["action"] == "members"
    assert payload["count"] == 2
    assert payload["members"][0]["user_id"] == "@admin:localhost"
    assert payload["members"][0]["display_name"] == "Admin"
    assert payload["members"][0]["power_level"] == 100
    assert payload["members"][1]["user_id"] == "@user:localhost"
    assert payload["members"][1]["power_level"] == 0
    ctx.client.joined_members.assert_awaited_once_with("!room:localhost")


@pytest.mark.asyncio
async def test_members_error_response() -> None:
    """Members should handle nio error responses."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    ctx.client.joined_members = AsyncMock(return_value=MagicMock(spec=nio.JoinedMembersError))

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="members"))

    assert payload["status"] == "error"
    assert "Failed to fetch members" in payload["message"]


@pytest.mark.asyncio
async def test_members_transport_error_returns_structured_error() -> None:
    """Members should convert transport errors into tool payloads."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    ctx.client.joined_members = AsyncMock(side_effect=ClientError("boom"))

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="members"))

    assert payload["status"] == "error"
    assert payload["action"] == "members"
    assert "Matrix request failed" in payload["message"]


@pytest.mark.asyncio
async def test_members_read_refused_for_a_membership_change_is_read_again() -> None:
    """A member list the client refused for a membership change during the read is read again."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    ctx.client.joined_members = AsyncMock(
        side_effect=[
            nio.LocalProtocolError("room membership changed during lookup"),
            nio.JoinedMembersResponse([nio.RoomMember("@user:localhost", "User", None)], "!room:localhost"),
        ],
    )

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="members"))

    assert payload["status"] == "ok"
    assert [member["user_id"] for member in payload["members"]] == ["@user:localhost"]


# --- threads ---

_MOCK_TARGET = "mindroom.custom_tools.matrix_room_threads.get_room_threads_listing"


def _thread_event(
    event_id: str = "$thread1",
    sender: str = "@alice:localhost",
    body: str = "Thread root",
    ts: int = 1000,
    reply_count: int = 0,
    latest_reply: dict[str, object] | None = None,
) -> nio.RoomMessageText:
    src: dict[str, object] = {
        "type": "m.room.message",
        "event_id": event_id,
        "sender": sender,
        "origin_server_ts": ts,
        "content": {"msgtype": "m.text", "body": body},
    }
    thread: dict[str, object] = {"count": reply_count} if reply_count else {}
    if latest_reply is not None:
        thread["io.mindroom.latest_reply"] = latest_reply
    if thread:
        src["unsigned"] = {"m.relations": {"m.thread": thread}}
    return cast("nio.RoomMessageText", nio.RoomMessageText.from_dict(src))


def _make_bundled_replacement(
    *,
    event_id: str,
    body: str,
    bundle_key: str | None = None,
    sender: str = "@editor:localhost",
    visible_body: str | None = None,
    msgtype: str = "m.text",
    long_text: dict[str, object] | None = None,
    url: str | None = None,
) -> dict[str, object]:
    new_content: dict[str, object] = {
        "body": body,
        "msgtype": msgtype,
    }
    if visible_body is not None:
        new_content["io.mindroom.visible_body"] = visible_body
    if long_text is not None:
        new_content["io.mindroom.long_text"] = long_text
    if url is not None:
        new_content["url"] = url

    replacement_event: dict[str, object] = {
        "type": "m.room.message",
        "event_id": f"{event_id}-edit",
        "sender": sender,
        "origin_server_ts": 9999,
        "content": {
            "body": f"* {body}",
            "msgtype": "m.text",
            "m.new_content": new_content,
            "m.relates_to": {
                "rel_type": "m.replace",
                "event_id": event_id,
            },
        },
    }
    if bundle_key is None:
        return replacement_event
    return {bundle_key: replacement_event}


@pytest.mark.asyncio
async def test_threads_happy_path() -> None:
    """Threads should return thread roots via get_room_threads_listing."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    e1 = _thread_event("$thread1", "@alice:localhost", "Thread root message", 1000, reply_count=5)
    e2 = _thread_event("$thread2", "@bob:localhost", "Another thread", 2000, reply_count=2)

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([e1, e2], None, False)) as mock:
        payload = json.loads(await tool.matrix_room(action="threads"))

    mock.assert_awaited_once()
    assert payload["status"] == "ok"
    assert payload["action"] == "threads"
    assert payload["count"] == 2
    assert payload["next_token"] is None
    assert payload["has_more"] is False
    assert payload["threads"][0]["thread_id"] == "$thread1"
    assert payload["threads"][0]["sender"] == "@alice:localhost"
    assert payload["threads"][0]["body_preview"] == "Thread root message"
    assert payload["threads"][0]["reply_count"] == 5
    assert payload["threads"][1]["thread_id"] == "$thread2"
    assert payload["threads"][1]["reply_count"] == 2
    assert "summary" not in payload["threads"][0]
    assert "workflow" not in payload["threads"][0]
    ctx.conversation_reader.read_strict.assert_not_awaited()
    ctx.client.room_get_state.assert_awaited_once_with(ctx.room_id)


@pytest.mark.asyncio
async def test_threads_precompute_trusted_sender_ids_once_for_previews() -> None:
    """Thread listings should resolve the trust set once and pass it through every preview."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    trusted_sender_ids = frozenset({"@mindroom_general:localhost"})
    events = [
        _thread_event("$thread1", body="Thread root message", reply_count=5),
        _thread_event("$thread2", body="Another thread", reply_count=2),
    ]

    async def _preview(
        event: nio.Event,
        *,
        client: nio.AsyncClient,
        config: Config,
        runtime_paths: object,
        trusted_sender_ids: frozenset[str],
        room_id: str | None = None,
        allows_timestamp: object = None,
    ) -> str:
        assert client is ctx.client
        assert config is ctx.config
        assert runtime_paths == ctx.runtime_paths
        assert trusted_sender_ids is trusted_sender_ids_for_assertion
        assert room_id == ctx.room_id
        assert callable(allows_timestamp)
        return event.body

    trusted_sender_ids_for_assertion = trusted_sender_ids

    with (
        tool_runtime_context(ctx),
        patch(_MOCK_TARGET, return_value=(events, None, False)),
        patch(
            "mindroom.custom_tools.matrix_room_threads.trusted_visible_sender_ids",
            return_value=trusted_sender_ids,
        ) as mock_trusted_sender_ids,
        patch(
            "mindroom.custom_tools.matrix_room_threads.thread_root_body_preview",
            new=AsyncMock(side_effect=_preview),
        ) as mock_preview,
    ):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "ok"
    assert [thread["body_preview"] for thread in payload["threads"]] == [
        "Thread root message",
        "Another thread",
    ]
    mock_trusted_sender_ids.assert_called_once_with(ctx.config, ctx.runtime_paths)
    assert mock_preview.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("bundle_key", [None, "event", "latest_event"])
async def test_threads_preview_prefers_bundled_replacement_body(
    bundle_key: str | None,
) -> None:
    """Threads should mirror matrix_message across supported bundled edit shapes."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    event = _thread_event("$thread1", body="Original body", reply_count=3)
    event.source["unsigned"] = {
        "m.relations": {
            "m.thread": {"count": 3},
            "m.replace": _make_bundled_replacement(
                event_id="$thread1",
                body="Edited body",
                bundle_key=bundle_key,
            ),
        },
    }

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([event], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "ok"
    assert payload["threads"][0]["body_preview"] == "Edited body"
    assert payload["threads"][0]["reply_count"] == 3


@pytest.mark.asyncio
async def test_threads_preview_prefers_trusted_canonical_body_from_bundled_replacement() -> None:
    """Threads should hide transient warmup text for trusted local bundled edits."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    event = _thread_event("$thread1", body="Original body", reply_count=3)
    event.source["unsigned"] = {
        "m.relations": {
            "m.thread": {"count": 3},
            "m.replace": _make_bundled_replacement(
                event_id="$thread1",
                body="Edited body\n\n⏳ Preparing isolated worker...",
                sender="@mindroom_general:localhost",
                visible_body="Edited body",
            ),
        },
    }

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([event], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "ok"
    assert payload["threads"][0]["body_preview"] == "Edited body"


@pytest.mark.asyncio
async def test_threads_preview_prefers_nested_bundled_replacement_over_wrapper_preview() -> None:
    """Threads should prefer nested bundled edits over stale wrapper previews."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    wrapper_replacement = _make_bundled_replacement(
        event_id="$thread1",
        body="wrapper body\n\n⏳ Preparing isolated worker...",
        sender="@mindroom_general:localhost",
    )
    wrapper_replacement["latest_event"] = _make_bundled_replacement(
        event_id="$thread1",
        body="Edited body\n\n⏳ Preparing isolated worker...",
        sender="@mindroom_general:localhost",
        visible_body="Edited body",
    )
    event = _thread_event("$thread1", body="Original body", reply_count=3)
    event.source["unsigned"] = {
        "m.relations": {
            "m.thread": {"count": 3},
            "m.replace": wrapper_replacement,
        },
    }

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([event], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "ok"
    assert payload["threads"][0]["body_preview"] == "Edited body"


@pytest.mark.asyncio
async def test_threads_preview_prefers_trusted_visible_body_without_bundled_replacement() -> None:
    """Threads should use canonical visible-body metadata for trusted non-bundled roots too."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    event = _thread_event(
        "$thread1",
        sender="@mindroom_general:localhost",
        body="Final root message\n\n⏳ Preparing isolated worker...",
        reply_count=3,
    )
    event.source["content"]["io.mindroom.visible_body"] = "Final root message"

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([event], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "ok"
    assert payload["threads"][0]["body_preview"] == "Final root message"


@pytest.mark.asyncio
async def test_threads_preview_resolves_large_file_root_through_canonical_visible_body() -> None:
    """Threads should hydrate large streamed m.file roots before building previews."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    serve_media_from_download(ctx.client)
    ctx.client.download = AsyncMock(
        return_value=MagicMock(
            spec=nio.DownloadResponse,
            body=json.dumps(
                {
                    "msgtype": "m.text",
                    "body": "Final large root message\n\n⏳ Preparing isolated worker...",
                    "io.mindroom.visible_body": "Final large root message",
                },
            ).encode("utf-8"),
        ),
    )
    event = nio.RoomMessageFile.from_dict(
        {
            "type": "m.room.message",
            "event_id": "$thread-large",
            "sender": "@mindroom_general:localhost",
            "origin_server_ts": 1000,
            "content": {
                "msgtype": "m.file",
                "body": "Preview root...",
                "info": {"mimetype": "application/json"},
                "io.mindroom.long_text": {
                    "version": 2,
                    "encoding": "matrix_event_content_json",
                },
                "url": "mxc://server/thread-large",
            },
            "unsigned": {"m.relations": {"m.thread": {"count": 3}}},
        },
    )

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([event], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "ok"
    assert payload["threads"][0]["body_preview"] == "Final large root message"


@pytest.mark.asyncio
async def test_threads_preview_preserves_empty_bundled_replacement_body() -> None:
    """Threads should keep empty bundled latest-edit bodies instead of falling back to stale root text."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    event = _thread_event("$thread1", body="ORIGINAL ROOT", reply_count=3)
    event.source["unsigned"] = {
        "m.relations": {
            "m.thread": {"count": 3},
            "m.replace": _make_bundled_replacement(
                event_id="$thread1",
                body="",
                sender="@mindroom_general:localhost",
            ),
        },
    }

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([event], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "ok"
    assert payload["threads"][0]["body_preview"] == ""


@pytest.mark.asyncio
async def test_threads_respects_limit() -> None:
    """Threads should forward the clamped limit and report has_more when next_token present."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    events = [_thread_event(f"$t{i}", body=f"Thread {i}", ts=i * 1000) for i in range(3)]

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=(events, _NEXT_BATCH_PAGE_TOKEN, True)) as mock:
        payload = json.loads(await tool.matrix_room(action="threads", limit=3))

    mock.assert_awaited_once_with(
        ctx.client,
        "!room:localhost",
        limit=3,
        page_token=None,
        include_standalone_roots=True,
        paginate=True,
        workflow=None,
    )
    assert payload["status"] == "ok"
    assert payload["count"] == 3
    assert payload["has_more"] is True
    assert payload["next_token"] == _NEXT_BATCH_PAGE_TOKEN


@pytest.mark.asyncio
async def test_threads_encrypted_event_preview() -> None:
    """Threads should show [encrypted] for MegolmEvent thread roots."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    encrypted_event = MagicMock(spec=nio.MegolmEvent)
    encrypted_event.event_id = "$enc_thread"
    encrypted_event.sender = "@alice:localhost"
    encrypted_event.server_timestamp = 1000
    encrypted_event.source = {}

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([encrypted_event], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["threads"][0]["body_preview"] == "[encrypted]"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unsigned",
    [
        [],
        {"m.relations": []},
        {"m.relations": {"m.thread": "malformed"}},
        {"m.relations": {"m.thread": {"count": True, "latest_event": "malformed"}}},
        {"m.relations": {"m.thread": {"count": "3", "latest_event": {"origin_server_ts": True}}}},
    ],
)
async def test_threads_malformed_thread_metadata_falls_back_to_zero_reply_count(unsigned: object) -> None:
    """Malformed m.thread metadata at any level should not crash thread serialization."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    event = _thread_event("$thread1", body="Thread root")
    event.source["unsigned"] = unsigned

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([event], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "ok"
    assert payload["threads"][0]["reply_count"] == 0
    assert "latest_activity_ts" not in payload["threads"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("page_token", "expected_page_token"),
    [
        (None, None),
        (_THREAD_PAGE_TOKEN, _THREAD_PAGE_TOKEN),
        (f"  {_THREAD_PAGE_TOKEN}  ", _THREAD_PAGE_TOKEN),
        ("   ", None),
    ],
)
async def test_threads_page_token_is_forwarded_stripped(
    page_token: str | None,
    expected_page_token: str | None,
) -> None:
    """page_token reaches get_room_threads_listing stripped; an omitted or blank one starts from the first page."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([], None, False)) as mock:
        payload = json.loads(await tool.matrix_room(action="threads", page_token=page_token))

    mock.assert_awaited_once_with(
        ctx.client,
        "!room:localhost",
        limit=20,
        page_token=expected_page_token,
        include_standalone_roots=True,
        paginate=True,
        workflow=None,
    )
    assert payload["status"] == "ok"


@pytest.mark.asyncio
async def test_threads_empty_room() -> None:
    """Threads should return empty list for rooms with no threads."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "ok"
    assert payload["count"] == 0
    assert payload["threads"] == []
    assert payload["next_token"] is None
    assert payload["has_more"] is False


@pytest.mark.asyncio
async def test_threads_error_propagation() -> None:
    """RoomThreadsPageError should propagate as structured error."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    with (
        tool_runtime_context(ctx),
        patch(_MOCK_TARGET, side_effect=RoomThreadsPageError(response="forbidden", errcode="M_FORBIDDEN")),
    ):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "error"
    assert payload["action"] == "threads"
    assert payload["errcode"] == "M_FORBIDDEN"
    assert payload["response"] == "forbidden"
    assert "retry_after_ms" not in payload


@pytest.mark.asyncio
async def test_threads_error_with_retry() -> None:
    """RoomThreadsPageError with retry_after_ms should include it in the response."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    with (
        tool_runtime_context(ctx),
        patch(
            _MOCK_TARGET,
            side_effect=RoomThreadsPageError(response="rate limited", errcode="M_LIMIT_EXCEEDED", retry_after_ms=5000),
        ),
    ):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "error"
    assert payload["retry_after_ms"] == 5000
    assert payload["errcode"] == "M_LIMIT_EXCEEDED"


@pytest.mark.asyncio
@pytest.mark.parametrize(("limit", "expected_limit"), [(None, 20), (0, 1), (999, 50)])
async def test_threads_limit_clamping_end_to_end(limit: int | None, expected_limit: int) -> None:
    """The thread limit defaults to 20 and is clamped to [1, 50] before reaching get_room_threads_listing."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([], None, False)) as mock:
        await tool.matrix_room(action="threads", limit=limit)

    mock.assert_awaited_once_with(
        ctx.client,
        "!room:localhost",
        limit=expected_limit,
        page_token=None,
        include_standalone_roots=True,
        paginate=True,
        workflow=None,
    )


# --- state ---


@pytest.mark.asyncio
async def test_state_specific_event_type() -> None:
    """State with event_type and empty state_key should return specific state event content."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    state_resp = MagicMock(spec=nio.RoomGetStateEventResponse)
    state_resp.content = {"name": "My Room"}
    ctx.client.room_get_state_event = AsyncMock(return_value=state_resp)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state", event_type="m.room.name", state_key=""))

    assert payload["status"] == "ok"
    assert payload["action"] == "state"
    assert payload["event_type"] == "m.room.name"
    assert payload["state_key"] == ""
    assert payload["content"] == {"name": "My Room"}
    ctx.client.room_get_state_event.assert_awaited_once_with("!room:localhost", "m.room.name", "")


@pytest.mark.asyncio
async def test_state_specific_event_with_state_key() -> None:
    """State with event_type and state_key should pass both to the API."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    state_resp = MagicMock(spec=nio.RoomGetStateEventResponse)
    state_resp.content = {"membership": "join", "displayname": "Alice"}
    ctx.client.room_get_state_event = AsyncMock(return_value=state_resp)

    with tool_runtime_context(ctx):
        payload = json.loads(
            await tool.matrix_room(
                action="state",
                event_type="m.room.member",
                state_key="@alice:localhost",
            ),
        )

    assert payload["status"] == "ok"
    assert payload["content"]["membership"] == "join"
    ctx.client.room_get_state_event.assert_awaited_once_with(
        "!room:localhost",
        "m.room.member",
        "@alice:localhost",
    )


@pytest.mark.asyncio
async def test_state_strips_event_type_and_state_key() -> None:
    """Padded event_type and state_key are stripped before the state lookup."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    state_resp = MagicMock(spec=nio.RoomGetStateEventResponse)
    state_resp.content = {"name": "Room"}
    ctx.client.room_get_state_event = AsyncMock(return_value=state_resp)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state", event_type=" m.room.name ", state_key="  "))

    assert payload["status"] == "ok"
    assert payload["state_key"] == ""
    ctx.client.room_get_state_event.assert_awaited_once_with("!room:localhost", "m.room.name", "")


@pytest.mark.asyncio
async def test_state_blank_event_type_reads_whole_room_state() -> None:
    """A blank event_type reads the room state summary instead of one state event."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    state_resp = MagicMock(spec=nio.RoomGetStateResponse)
    state_resp.events = []
    ctx.client.room_get_state = AsyncMock(return_value=state_resp)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state", event_type="   "))

    assert payload["status"] == "ok"
    ctx.client.room_get_state.assert_awaited_once_with("!room:localhost")
    ctx.client.room_get_state_event.assert_not_called()


@pytest.mark.asyncio
async def test_state_specific_event_error() -> None:
    """State should handle error when fetching specific state event."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    ctx.client.room_get_state_event = AsyncMock(return_value=MagicMock(spec=nio.RoomGetStateEventError))

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state", event_type="m.room.name", state_key=""))

    assert payload["status"] == "error"
    assert "Failed to fetch state event" in payload["message"]


@pytest.mark.asyncio
async def test_state_specific_event_transport_error_returns_structured_error() -> None:
    """State event lookups should convert transport errors into tool payloads."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    ctx.client.room_get_state_event = AsyncMock(side_effect=ClientError("boom"))

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state", event_type="m.room.name", state_key=""))

    assert payload["status"] == "error"
    assert payload["action"] == "state"
    assert "Matrix request failed" in payload["message"]


@pytest.mark.asyncio
async def test_state_event_type_without_state_key_lists_all_matching_events_with_full_content() -> None:
    """State with event_type and omitted state_key lists all matching events with full content."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    long_notes = "x" * 400
    state_resp = MagicMock(spec=nio.RoomGetStateResponse)
    state_resp.events = [
        {"type": "m.room.name", "state_key": "", "content": {"name": "Test"}},
        {"type": "com.example.pr", "state_key": "repo#1", "content": {"title": "First", "notes": long_notes}},
        {"type": "m.room.member", "state_key": "@alice:localhost", "content": {"membership": "join"}},
        {"type": "com.example.pr", "state_key": "repo#2", "content": {"title": "Second"}},
    ]
    ctx.client.room_get_state = AsyncMock(return_value=state_resp)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state", event_type=" com.example.pr "))

    assert payload == {
        "status": "ok",
        "tool": "matrix_room",
        "action": "state",
        "room_id": "!room:localhost",
        "event_type": "com.example.pr",
        "count": 2,
        "events": [
            {"state_key": "repo#1", "content": {"title": "First", "notes": long_notes}},
            {"state_key": "repo#2", "content": {"title": "Second"}},
        ],
    }
    ctx.client.room_get_state.assert_awaited_once_with("!room:localhost")
    ctx.client.room_get_state_event.assert_not_called()


@pytest.mark.asyncio
async def test_state_event_type_without_state_key_is_not_capped_at_max() -> None:
    """Type-filtered state queries return every matching event without the summary cap."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    total = MatrixRoomTools._MAX_STATE_EVENTS + 25
    state_resp = MagicMock(spec=nio.RoomGetStateResponse)
    state_resp.events = [
        {"type": "com.example.item", "state_key": f"k{i}", "content": {"index": i}} for i in range(total)
    ]
    ctx.client.room_get_state = AsyncMock(return_value=state_resp)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state", event_type="com.example.item"))

    assert payload["status"] == "ok"
    assert payload["event_type"] == "com.example.item"
    assert payload["count"] == total
    assert len(payload["events"]) == total
    assert payload["events"][-1] == {"state_key": f"k{total - 1}", "content": {"index": total - 1}}


@pytest.mark.asyncio
async def test_state_event_type_without_state_key_zero_matches() -> None:
    """Type-filtered state queries return an empty list when no events match."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    state_resp = MagicMock(spec=nio.RoomGetStateResponse)
    state_resp.events = [{"type": "m.room.name", "state_key": "", "content": {"name": "Test"}}]
    ctx.client.room_get_state = AsyncMock(return_value=state_resp)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state", event_type="com.example.missing"))

    assert payload["status"] == "ok"
    assert payload["event_type"] == "com.example.missing"
    assert payload["count"] == 0
    assert payload["events"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mock_kwargs", "expected_fragment"),
    [
        ({"return_value": MagicMock(spec=nio.RoomGetStateError)}, "Failed to fetch room state"),
        ({"side_effect": ClientError("boom")}, "Matrix request failed"),
        ({"side_effect": TimeoutError()}, "Matrix request failed"),
    ],
)
async def test_state_event_type_without_state_key_errors_include_event_type(
    mock_kwargs: dict[str, object],
    expected_fragment: str,
) -> None:
    """Type-filtered state query failures return structured errors carrying event_type."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    ctx.client.room_get_state = AsyncMock(**mock_kwargs)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state", event_type="com.example.pr"))

    assert payload["status"] == "error"
    assert payload["action"] == "state"
    assert payload["room_id"] == "!room:localhost"
    assert payload["event_type"] == "com.example.pr"
    assert expected_fragment in payload["message"]


@pytest.mark.asyncio
async def test_state_full_dump() -> None:
    """State without event_type should return summarized state events."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    state_resp = MagicMock(spec=nio.RoomGetStateResponse)
    state_resp.events = [
        {"type": "m.room.name", "state_key": "", "content": {"name": "Test"}},
        {"type": "m.room.topic", "state_key": "", "content": {"topic": "A topic"}},
        {"type": "m.room.member", "state_key": "@alice:localhost", "content": {"membership": "join"}},
        {"type": "m.room.member", "state_key": "@bob:localhost", "content": {"membership": "join"}},
    ]
    ctx.client.room_get_state = AsyncMock(return_value=state_resp)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state"))

    assert payload["status"] == "ok"
    assert payload["action"] == "state"
    # m.room.member events should be elided from the events list
    assert payload["count"] == 2
    event_types = [e["type"] for e in payload["events"]]
    assert "m.room.member" not in event_types
    assert "m.room.name" in event_types
    assert "m.room.topic" in event_types
    # But state_summary should count all types
    assert payload["state_summary"]["m.room.member"] == 2
    assert payload["state_summary"]["m.room.name"] == 1


@pytest.mark.asyncio
async def test_state_full_dump_caps_at_max() -> None:
    """State full dump should cap at MAX_STATE_EVENTS."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    state_resp = MagicMock(spec=nio.RoomGetStateResponse)
    state_resp.events = [{"type": f"custom.type.{i}", "state_key": "", "content": {"data": i}} for i in range(150)]
    ctx.client.room_get_state = AsyncMock(return_value=state_resp)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state"))

    assert payload["status"] == "ok"
    assert payload["count"] == MatrixRoomTools._MAX_STATE_EVENTS


@pytest.mark.asyncio
async def test_state_full_dump_error() -> None:
    """State should handle error when fetching full room state."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    ctx.client.room_get_state = AsyncMock(return_value=MagicMock(spec=nio.RoomGetStateError))

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state"))

    assert payload["status"] == "error"
    assert "Failed to fetch room state" in payload["message"]


@pytest.mark.asyncio
async def test_state_full_dump_transport_error_returns_structured_error() -> None:
    """Full state dumps should convert transport errors into tool payloads."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    ctx.client.room_get_state = AsyncMock(side_effect=TimeoutError())

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_room(action="state"))

    assert payload["status"] == "error"
    assert payload["action"] == "state"
    assert "Matrix request failed" in payload["message"]


# --- Default room_id ---


# --- Implied tool auto-include ---


def test_matrix_room_implied_by_matrix_message() -> None:
    """matrix_room should be auto-included when matrix_message is in an agent's tools."""
    assert "matrix_room" in Config.IMPLIED_TOOLS.get("matrix_message", ())


@pytest.mark.asyncio
async def test_threads_includes_latest_activity_ts() -> None:
    """Threads should expose latest activity separately from root creation time."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    thread_root = _thread_event(
        event_id="$thread-root",
        sender="@alice:localhost",
        ts=1234,
        body="Root message body",
        reply_count=4,
    )
    thread_root.source["unsigned"] = {
        "m.relations": {
            "m.thread": {
                "count": 4,
                "latest_event": {
                    "event_id": "$thread-reply",
                    "origin_server_ts": 5678,
                },
            },
        },
    }

    with (
        patch(
            _MOCK_TARGET,
            new=AsyncMock(return_value=([thread_root], None, False)),
        ),
        patch(
            "mindroom.custom_tools.matrix_room_threads.thread_root_body_preview",
            new=AsyncMock(return_value="Resolved root message body"),
        ) as mock_preview,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_room(action="threads", limit=1))

    assert payload["status"] == "ok"
    assert payload["threads"] == [
        {
            "thread_id": "$thread-root",
            "sender": "@alice:localhost",
            "timestamp": 1234,
            "latest_activity_ts": 5678,
            "body_preview": "Resolved root message body",
            "reply_count": 4,
        },
    ]
    mock_preview.assert_awaited_once()


@pytest.mark.asyncio
async def test_threads_resolves_large_bundled_replacement_through_canonical_visible_body() -> None:
    """Threads should hydrate large bundled latest edits before building previews."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    serve_media_from_download(ctx.client)
    ctx.client.download = AsyncMock(
        return_value=MagicMock(
            spec=nio.DownloadResponse,
            body=json.dumps(
                {
                    "msgtype": "m.text",
                    "body": "Final bundled edit\n\n⏳ Preparing isolated worker...",
                    "io.mindroom.visible_body": "Final bundled edit",
                },
            ).encode("utf-8"),
        ),
    )
    thread_root = _thread_event(
        event_id="$thread-root",
        sender="@alice:localhost",
        ts=1234,
        body="Original root",
        reply_count=4,
    )
    thread_root.source["unsigned"] = {
        "m.relations": {
            "m.thread": {"count": 4},
            "m.replace": _make_bundled_replacement(
                event_id="$thread-root",
                body="Preview latest edit...",
                msgtype="m.file",
                sender="@mindroom_general:localhost",
                long_text={
                    "version": 2,
                    "encoding": "matrix_event_content_json",
                },
                url="mxc://server/thread-root-edit",
            ),
        },
    }

    with (
        patch(
            _MOCK_TARGET,
            new=AsyncMock(return_value=([thread_root], None, False)),
        ),
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_room(action="threads", limit=1))

    assert payload["status"] == "ok"
    assert payload["threads"][0]["body_preview"] == "Final bundled edit"


@pytest.mark.asyncio
async def test_threads_skips_malformed_roots() -> None:
    """Threads should skip malformed roots instead of crashing the whole action."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    thread_root = _thread_event(
        event_id="$thread-root",
        sender="@alice:localhost",
        ts=1234,
        body="Root message body",
        reply_count=4,
    )

    class MalformedThreadRoot:
        event_id: ClassVar[object] = None
        sender: ClassVar[str] = "@broken:localhost"
        server_timestamp: ClassVar[int] = 1234
        source: ClassVar[dict[str, object]] = {
            "type": "m.room.message",
            "content": {"msgtype": "m.text", "body": "broken"},
        }

    with (
        patch(
            _MOCK_TARGET,
            new=AsyncMock(return_value=([MalformedThreadRoot(), thread_root], None, False)),
        ),
        patch(
            "mindroom.custom_tools.matrix_room_threads.thread_root_body_preview",
            new=AsyncMock(return_value="Resolved root message body"),
        ) as mock_preview,
        patch("mindroom.custom_tools.matrix_room_threads.logger.warning") as mock_warning,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "ok"
    assert payload["count"] == 1
    assert payload["threads"] == [
        {
            "thread_id": "$thread-root",
            "sender": "@alice:localhost",
            "timestamp": 1234,
            "body_preview": "Resolved root message body",
            "reply_count": 4,
        },
    ]
    mock_preview.assert_awaited_once_with(
        thread_root,
        client=ctx.client,
        config=ctx.config,
        runtime_paths=ctx.runtime_paths,
        trusted_sender_ids=ANY,
        room_id=ctx.room_id,
        allows_timestamp=ANY,
    )
    mock_warning.assert_called_once()


_AGENT_ID = "@mindroom_general:localhost"


def _thread_message(event_id: str, body: str, ts: int) -> ResolvedVisibleMessage:
    return ResolvedVisibleMessage.synthetic(
        sender="@alice:localhost",
        body=body,
        event_id=event_id,
        timestamp=ts,
        thread_id="$thread1",
    )


def _summary_notice(
    event_id: str,
    summary: str,
    ts: int,
    *,
    model: str = "summary-model",
    pinned: bool | None = None,
    sender: str = _AGENT_ID,
) -> ResolvedVisibleMessage:
    metadata: dict[str, object] = {
        "version": 1,
        "summary": summary,
        "message_count": 2,
        "generated_at": f"2026-01-01T00:00:0{ts // 1000}+00:00",
        "model": model,
    }
    if pinned is not None:
        metadata["pinned"] = pinned
    return ResolvedVisibleMessage.synthetic(
        sender=sender,
        body=summary,
        event_id=event_id,
        timestamp=ts,
        content={"msgtype": "m.notice", "body": summary, "io.mindroom.thread_summary": metadata},
        thread_id="$thread1",
    )


def _edited(message: ResolvedVisibleMessage, edit: ResolvedVisibleMessage) -> ResolvedVisibleMessage:
    message.apply_edit(body=edit.body, timestamp=edit.timestamp, latest_event_id=edit.event_id, content=edit.content)
    return message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("summaries", "expected_summary", "expected_pinned"),
    [
        pytest.param([], None, False, id="no-summary"),
        pytest.param([_summary_notice("$auto", "Automatic title", 3000)], "Automatic title", False, id="automatic"),
        pytest.param(
            [
                _summary_notice("$auto", "Automatic title", 3000),
                _summary_notice("$manual", "Manual title", 4000, model="manual", pinned=True),
            ],
            "Manual title",
            True,
            id="manual-pinned",
        ),
        pytest.param(
            [
                _summary_notice("$manual", "Manual title", 3000, model="manual", pinned=True),
                _summary_notice("$release", "Released title", 4000, model="manual", pinned=False),
                _summary_notice("$auto", "Newer automatic title", 5000),
            ],
            "Newer automatic title",
            False,
            id="later-unpinned",
        ),
        pytest.param(
            [
                _edited(
                    _summary_notice("$manual", "Manual title", 3000, model="manual", pinned=True),
                    _summary_notice("$manual-edit", "Edited title", 5000, model="manual", pinned=True),
                ),
                _summary_notice("$auto", "Automatic title", 4000),
            ],
            "Edited title",
            True,
            id="edited-after-later-summary",
        ),
    ],
)
async def test_threads_show_current_summary_and_pin_state(
    summaries: list[ResolvedVisibleMessage],
    expected_summary: str | None,
    *,
    expected_pinned: bool,
) -> None:
    """Each thread row carries the title the thread shows now and whether automatic summaries keep off it."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    history = [
        _thread_message("$thread1", "Thread root", 1000),
        _thread_message("$reply", "A reply", 2000),
        *summaries,
    ]
    serve_conversation_reader(ctx.conversation_reader, history, room_id="!room:localhost", thread_id="$thread1")

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([_thread_event("$thread1")], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads", include_summaries=True))

    assert payload["status"] == "ok"
    thread = payload["threads"][0]
    assert thread["summary"] == expected_summary
    assert thread["summary_pinned"] is expected_pinned
    ctx.conversation_reader.read_strict.assert_awaited_once_with(
        room_id="!room:localhost",
        thread_id="$thread1",
        limit=ANY,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["truncated", "read-error"])
async def test_threads_omit_summary_when_thread_history_is_incomplete(failure: str) -> None:
    """A thread whose full history is unavailable gets no summary fields rather than a guess from a suffix."""
    tool = MatrixRoomTools()
    ctx = _make_context()
    history = [_summary_notice("$auto", "Automatic title", 3000)]
    serve_conversation_reader(
        ctx.conversation_reader,
        history,
        room_id="!room:localhost",
        thread_id="$thread1",
        hydration_truncated=failure == "truncated",
    )
    if failure == "read-error":
        ctx.conversation_reader.read_strict.side_effect = RuntimeError("history unavailable")

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([_thread_event("$thread1")], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads", include_summaries=True))

    assert payload["status"] == "ok"
    thread = payload["threads"][0]
    assert thread["thread_id"] == "$thread1"
    assert "summary" not in thread
    assert "summary_pinned" not in thread


def _human_pin_context(tmp_path: Path, *, sender: str, room_cached: bool) -> ToolRuntimeContext:
    """Return a context whose thread holds one manual pinned title written by a person."""
    config = membership_config(tmp_path, access={"users": ["@owner:example.com"]})
    client = make_matrix_client_mock()
    if not room_cached:
        client.rooms = {}
    ctx = make_test_tool_runtime_context(
        agent_name="talent",
        target=MessageTarget.resolve(room_id="!room:x", thread_id="$thread1", reply_to_event_id=None),
        requester_id="@owner:example.com",
        client=client,
        config=config,
        runtime_paths=runtime_paths_for(config),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        room=None,
        agent_reply_memberships=AgentReplyMembershipIndex(),
    )
    notice = _summary_notice("$human", "Human title", 3000, model="manual", pinned=True, sender=sender)
    history = [_thread_message("$thread1", "Thread root", 1000), notice]
    serve_conversation_reader(ctx.conversation_reader, history, room_id="!room:x", thread_id="$thread1")
    return ctx


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_threads_show_title_pinned_by_a_person(tmp_path: Path) -> None:
    """A title a person pinned shows up like one the agent pinned."""
    tool = MatrixRoomTools()
    ctx = _human_pin_context(tmp_path, sender="@owner:example.com", room_cached=True)

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([_thread_event("$thread1")], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads", include_summaries=True))

    assert payload["status"] == "ok"
    assert payload["threads"][0]["summary"] == "Human title"
    assert payload["threads"][0]["summary_pinned"] is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_threads_omit_summary_while_pin_authority_is_pending(tmp_path: Path) -> None:
    """A person's pin that room membership cannot yet authorize leaves the fields out instead of guessing."""
    tool = MatrixRoomTools()
    ctx = _human_pin_context(tmp_path, sender="@outsider:example.com", room_cached=False)

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([_thread_event("$thread1")], None, False)):
        payload = json.loads(await tool.matrix_room(action="threads", include_summaries=True))

    assert payload["status"] == "ok"
    assert payload["threads"][0]["thread_id"] == "$thread1"
    assert "summary" not in payload["threads"][0]
    assert "summary_pinned" not in payload["threads"][0]


@pytest.mark.asyncio
async def test_threads_returns_structured_transport_error() -> None:
    """Threads should convert transport exceptions into structured tool errors."""
    tool = MatrixRoomTools()
    ctx = _make_context()

    with (
        patch(
            _MOCK_TARGET,
            new=AsyncMock(
                side_effect=RoomThreadsPageError(
                    response="TimeoutError: request timed out",
                ),
            ),
        ),
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_room(action="threads"))

    assert payload["status"] == "error"
    assert payload["action"] == "threads"
    assert payload["room_id"] == ctx.room_id
    assert payload["response"] == "TimeoutError: request timed out"
    assert "errcode" not in payload
    assert "retry_after_ms" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize("other_room", [False, True])
async def test_room_info_exposes_only_selected_rooms_conversation(*, other_room: bool) -> None:
    """Current targeting metadata belongs to room discovery and must not leak across rooms."""
    ctx = _make_context(thread_id="$current-thread")
    room_id = "!other:localhost" if other_room else ctx.room_id
    ctx.client.rooms[room_id] = _make_cached_room(room_id)
    with tool_runtime_context(ctx), patch("mindroom.custom_tools.matrix_room.room_access_allowed", return_value=True):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="room_info", room_id=room_id))
    assert payload["status"] == "ok"
    assert payload["thread_id"] == (None if other_room else "$current-thread")
    assert payload["reply_to_event_id"] is None
    assert payload["requester_id"] == ctx.requester_id
    assert payload["agent_name"] == ctx.agent_name


# --- threads: workflow groups ---


def _tag_event(thread_id: str, tag: str, data: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "type": "com.mindroom.thread.tags",
        "state_key": json.dumps([thread_id, tag], separators=(",", ":")),
        "sender": "@user:localhost",
        "origin_server_ts": _RESOLVED_AT_MS,
        "content": {"set_by": "@user:localhost", "set_at": "2026-01-01T00:00:00+00:00", "data": data or {}},
    }


_RESOLVED_AT_MS = int(datetime(2026, 1, 1, tzinfo=UTC).timestamp() * 1000)


_SNOOZE_END_MS = int(datetime(2999, 1, 1, tzinfo=UTC).timestamp() * 1000)


def _workflow_context(events: list[dict[str, object]]) -> ToolRuntimeContext:
    """A context whose room state holds `events` and in which the general agent is replying in `$busy`."""
    ctx = _make_context()
    ctx.client.room_get_state.return_value = _shared_room_state(events=events, room_id="!room:localhost")
    bot = MagicMock(
        active_working_thread_ids_for_room=lambda room_id: frozenset({"$busy"} if room_id == ctx.room_id else ()),
    )
    return replace(ctx, orchestrator=MagicMock(agent_bots={"general": bot}))


_ROOM_MODE_STATE: dict[str, object] = {
    "type": ROOM_THREAD_MODE_EVENT_TYPE,
    "state_key": "",
    "content": {"mode": "room"},
}
_SNOOZE = {"until": "2999-01-01T00:00:00Z"}


def _serve_workflow_pages(
    ctx: ToolRuntimeContext,
    pages: dict[tuple[str, str | None], tuple[list[nio.Event], str | None] | RoomThreadsError],
    *,
    messages: dict[tuple[str, str | None], tuple[list[nio.Event], str | None]] | None = None,
) -> Counter[str]:
    counts: Counter[str] = Counter()
    ctx.client.access_token = "test-token"  # noqa: S105

    async def send(response_class: type, _method: str, path: str, response_data: tuple[str]) -> object:
        (room_id,) = response_data
        token = parse_qs(urlsplit(path).query).get("from", [None])[0]
        if "/messages?" in path:
            roots, following = ([], None) if messages is None else messages[room_id, token]
            wire = {"chunk": [event.source for event in roots], "start": token or "head"}
            if following is not None:
                wire["end"] = following
            return response_class.from_dict(wire, room_id)
        assert "/threads?" in path
        counts[room_id] += 1
        answer = pages[room_id, token]
        if isinstance(answer, RoomThreadsError):
            return answer
        roots, following = answer
        wire = {"chunk": [{**event.source, "room_id": room_id} for event in roots]}
        if following is not None:
            wire["next_batch"] = following
        return response_class.from_dict(wire, room_id)

    ctx.client._send = AsyncMock(side_effect=send)
    return counts


def _four_roots() -> tuple[list[nio.Event], list[dict[str, object]]]:
    roots = [_thread_event(event_id) for event_id in ("$open", "$resolved", "$snoozed", "$busy")]
    state = [
        _tag_event("$resolved", "resolved"),
        _tag_event("$snoozed", "snoozed", _SNOOZE),
        _tag_event("$busy", "snoozed", _SNOOZE),
    ]
    return roots, state


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow", [None, "all"])
async def test_threads_requests_only_state_the_listing_uses(workflow: str | None) -> None:
    """Room mode always controls the listing; labels additionally need tag and task facts."""
    resolved = _thread_event("$resolved")
    ctx = _workflow_context([_ROOM_MODE_STATE, _tag_event("$resolved", "resolved")])
    assert ctx.orchestrator is not None
    ctx.orchestrator.reactive_triggers.event_sources = EventSourceRegistry(lambda: ctx.config, AsyncMock())
    full_state = ctx.client.room_get_state.return_value

    async def select(_client: nio.AsyncClient, room_id: str, event_types: tuple[str, ...]) -> nio.RoomGetStateResponse:
        return nio.RoomGetStateResponse([event for event in full_state.events if event["type"] in event_types], room_id)

    read = AsyncMock(side_effect=select)
    with (
        patch.object(type(ctx.client), "room_get_filtered_state", read, create=True),
        tool_runtime_context(ctx),
        patch(_MOCK_TARGET, return_value=([resolved], None, False)) as listing,
    ):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow=workflow))
    assert listing.await_args.kwargs["include_standalone_roots"] is False
    types = (*AUTHORIZATION_STATE_TYPES, ROOM_THREAD_MODE_EVENT_TYPE)
    if workflow is not None:
        types += (
            "m.room.pinned_events",
            THREAD_TAGS_EVENT_TYPE,
            BACKGROUND_JOBS_EVENT_TYPE,
            *SCHEDULED_TASK_EVENT_TYPES,
        )
        assert payload["threads"][0]["workflow"] == "done"
    else:
        assert "workflow" not in payload["threads"][0]
    read.assert_awaited_once_with(ctx.client, ctx.room_id, types)
    ctx.client.room_get_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_threads_rows_carry_their_workflow_group() -> None:
    """With a workflow, every row is labelled from one room-state read and the bots' running replies."""
    roots, state = _four_roots()
    ctx = _workflow_context(state)

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=(roots, None, False)):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="all"))

    labels = [{key: row[key] for key in ("workflow", "why", "back_at") if key in row} for row in payload["threads"]]
    assert labels == [
        {"workflow": "needs_you", "why": "your_turn"},
        {"workflow": "done"},
        {"workflow": "later", "back_at": _SNOOZE_END_MS},
        {"workflow": "working"},
    ]
    ctx.client.room_get_state.assert_awaited_once_with("!room:localhost")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workflow", "expected"),
    [
        ("needs_you", ["$open"]),
        ("working", ["$busy"]),
        ("later", ["$snoozed"]),
        ("all", ["$open", "$resolved", "$snoozed", "$busy"]),
    ],
)
async def test_threads_workflow_filter_keeps_only_the_asked_group(workflow: str, expected: list[str]) -> None:
    """Active replies beat snoozes; rows from other groups are dropped before previews are built."""
    roots, state = _four_roots()
    ctx = _workflow_context(state)

    _serve_workflow_pages(ctx, {(ctx.room_id, None): (roots, None)})
    with (
        tool_runtime_context(ctx),
        patch(
            "mindroom.custom_tools.matrix_room_threads.thread_root_body_preview",
            new=AsyncMock(return_value="preview"),
        ) as mock_preview,
    ):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow=workflow))

    assert [row["thread_id"] for row in payload["threads"]] == expected
    assert mock_preview.await_count == len(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(("workflow", "page_count"), [("later", 6), ("needs_you", 9)])
async def test_threads_filter_finds_matches_buried_behind_resolved_roots(workflow: str, page_count: int) -> None:
    """A single filtered call can find older matches in a busy room, including room-mode rooms."""
    match_pages = {0, 2, page_count - 1} if workflow == "later" else {page_count - 1}
    matches = [f"$match-{index}" for index in sorted(match_pages)]
    state = [_ROOM_MODE_STATE, *(_tag_event(tid, "snoozed", _SNOOZE) for tid in matches if workflow == "later")]
    ctx = _workflow_context(state)
    pages = {}
    for i in range(page_count):
        roots = [_thread_event(f"$done-{i}-{j}") for j in range(100 if i not in match_pages else 99)]
        state.extend(_tag_event(root.event_id, "resolved") for root in roots)
        if i in match_pages:
            roots.append(_thread_event(f"$match-{i}", ts=2000 - i))
        following = str(i + 1) if i + 1 < page_count or workflow == "later" else None
        pages[ctx.room_id, str(i) if i else None] = roots, following
    ctx.client.room_get_state.return_value = _shared_room_state(ctx.room_id, state)
    counts = _serve_workflow_pages(ctx, pages)
    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=None):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow=workflow))
    assert [row["thread_id"] for row in payload["threads"]] == matches
    assert payload["next_token"] is None
    assert not payload["has_more"]
    assert counts[ctx.room_id] == page_count == ctx.client._send.await_count
    ctx.client.room_get_state.assert_awaited_once_with(ctx.room_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow", ["working", "later"])
async def test_threads_closed_bucket_without_candidates_reads_no_pages(workflow: str) -> None:
    """A resolved live reply is not a Working candidate; neither bucket needs to scan the room."""
    ctx = _workflow_context([_tag_event("$busy", "resolved")])
    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=None):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow=workflow))
    assert (payload["threads"], payload["count"], payload["next_token"], payload["has_more"]) == ([], 0, None, False)
    ctx.client._send.assert_not_awaited()


@pytest.mark.asyncio
async def test_threads_workflow_distinguishes_approval_holds_and_unpaused_runs(tmp_path: Path) -> None:
    """A durable hold and a foreground pause wait on the requester; a continuation with a live lease is Working."""
    ctx = _workflow_context([_ROOM_MODE_STATE])
    bot = _bot(tmp_path)
    bot.client = None
    ctx = replace(ctx, orchestrator=MagicMock(agent_bots={"general": bot}))
    tid = "$busy"
    _serve_workflow_pages(ctx, {(ctx.room_id, None): ([_thread_event(tid)], None)})
    manager = MagicMock(pending_approval_threads=AsyncMock(return_value={tid: 5000}))
    paused = PausedReply(bot._journal_principal_id, "approval-1", ctx.room_id, tid)
    store = bot._journal_store
    await store.backend.write(lambda tx: approval_signals.paused(tx, paused))
    lifecycle = bot._response_runner.lifecycle_coordinator
    lifecycle.follow_approval_holds(store.approval_signals, paused.principal_id, freed=lambda _room: None)

    async def check(workflow: Literal["needs_you", "working"], why: str | None) -> None:
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow=workflow))
        (row,) = payload["threads"]
        assert (row["thread_id"], row["workflow"], row.get("why")) == (tid, workflow, why)

    try:
        with patch(_APPROVAL_STORE, return_value=manager), tool_runtime_context(ctx):
            assert tid in bot.active_thread_ids_for_room(ctx.room_id)
            assert tid not in bot.active_working_thread_ids_for_room(ctx.room_id)
            await check("needs_you", "approval")
            async with bot._active_runs.track(ctx.room_id, tid):
                assert tid in bot.active_working_thread_ids_for_room(ctx.room_id)
                await check("working", None)
                with pause_current_active_run():
                    assert tid not in bot.active_working_thread_ids_for_room(ctx.room_id)
                    await check("needs_you", "approval")
    finally:
        lifecycle.stop_following_approval_holds()
        await bot._active_runs.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("workflow", "expected"), [("later", "resting"), ("needs_you", "asking")])
async def test_threads_resting_schedule_checks_questions_before_filling_page(workflow: str, expected: str) -> None:
    """A question moves a scheduled root back to needs_you; the rejected row must not take a slot."""
    ctx = _workflow_context([_ROOM_MODE_STATE])
    reply = {"sender": _AGENT_ID, "origin_server_ts": int(time.time() * 1000), "content": _question_prompt()}
    asking = _thread_event(
        "$asking",
        sender=ctx.requester_id,
        latest_reply=reply,
        ts=1000 if workflow == "later" else 500,
    )
    resting = _thread_event("$resting", ts=1000 if workflow == "needs_you" else 500)
    first, second = (asking, resting) if workflow == "later" else (resting, asking)
    counts = _serve_workflow_pages(
        ctx,
        {(ctx.room_id, None): ([first], "older"), (ctx.room_id, "older"): ([second], None)},
    )
    with (
        tool_runtime_context(ctx),
        patch(_APPROVAL_STORE, return_value=None),
        patch(
            "mindroom.custom_tools.matrix_room_threads.room_thread_facts",
            return_value={
                "$resting": {"scheduled_task_count": 1},
                "$asking": {"scheduled_task_count": 1},
            },
        ),
    ):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow=workflow, limit=1))
    (row,) = payload["threads"]
    assert row["thread_id"] == f"${expected}"
    assert row.get("why") == ("question" if workflow == "needs_you" else None)
    assert counts == {ctx.room_id: 2}


@pytest.mark.asyncio
async def test_threads_workflow_uses_persisted_reactive_and_external_triggers() -> None:
    """Active triggers wait in Later unless a question or approval needs the requester."""
    ctx = _workflow_context([_ROOM_MODE_STATE])
    persist_schedule_writer(ctx.runtime_paths, _AGENT_ID, entity_name="general")
    store = ReactiveTriggerStore(ctx.runtime_paths)
    for record in (
        reactive_room_trigger("idle", ctx.room_id, "$reactive"),
        reactive_room_trigger("asking", ctx.room_id, "$asking"),
        reactive_room_trigger("disabled", ctx.room_id, "$disabled", enabled=False),
    ):
        store.create_trigger(record)
    save_external_triggers(
        ctx.runtime_paths,
        external_room_trigger("idle", ctx.room_id, "$external"),
        external_room_trigger("approval", ctx.room_id, "$approval"),
        external_room_trigger("expired", ctx.room_id, "$expired", expires_at=1),
    )
    reply = {"sender": _AGENT_ID, "origin_server_ts": int(time.time() * 1000), "content": _question_prompt()}
    roots = [_thread_event(tid) for tid in ("$reactive", "$external", "$approval", "$disabled", "$expired")]
    roots.append(_thread_event("$asking", sender=ctx.requester_id, latest_reply=reply))
    _serve_workflow_pages(ctx, {(ctx.room_id, None): (roots, None)})
    manager = MagicMock(pending_approval_threads=AsyncMock(return_value={"$approval": 5000}))

    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=manager):
        later = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="later"))["threads"]
        needs_you = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="needs_you"))["threads"]

    assert {row["thread_id"] for row in later} == {"$reactive", "$external"}
    assert all(row["workflow"] == "later" and "back_at" not in row for row in later)
    assert {row["thread_id"]: (row["workflow"], row["why"]) for row in needs_you} == {
        "$asking": ("needs_you", "question"),
        "$approval": ("needs_you", "approval"),
        "$disabled": ("needs_you", "your_turn"),
        "$expired": ("needs_you", "your_turn"),
    }


@pytest.mark.asyncio
async def test_threads_workflow_respects_registered_trigger_visibility_and_pauses() -> None:
    """Private triggers affect only the owner, and a pause affects only viewers allowed to see it."""
    owner, other = "@user:localhost", "@other:localhost"
    members = [
        {
            "type": "m.room.member",
            "state_key": user,
            "sender": user,
            "origin_server_ts": 0,
            "content": {"membership": "join"},
        }
        for user in (owner, other)
    ]
    arbitrary_state = {"type": "com.example.source", "state_key": "", "content": {"enabled": True}}
    ctx = _workflow_context([_ROOM_MODE_STATE, arbitrary_state, *members])
    registry = EventSourceRegistry(lambda: ctx.config, AsyncMock())
    private = FakeEventSource("private", private_room_only=True)
    paused = FakeEventSource("paused", delivery_decision=EventSourceAccessDenial(reason="account changed"))
    store = ReactiveTriggerStore(ctx.runtime_paths)
    for source in (private, paused):
        registry.register(source)
        name = source.source_id
        store.create_trigger(registered_room_trigger(name, name, ctx.room_id, f"${name}", owner_user_id=owner))
    assert ctx.orchestrator is not None
    ctx.orchestrator.reactive_triggers.event_sources = registry
    roots = [_thread_event("$private"), _thread_event("$paused")]
    _serve_workflow_pages(ctx, {(ctx.room_id, None): (roots, None)})

    async def labels(requester_id: str) -> dict[str, tuple[str, str | None]]:
        with tool_runtime_context(replace(ctx, requester_id=requester_id)):
            payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="all"))
        return {row["thread_id"]: (row["workflow"], row.get("why")) for row in payload["threads"]}

    filtered = AsyncMock(side_effect=AssertionError("plugin source must see full state"))
    with patch.object(type(ctx.client), "room_get_filtered_state", filtered, create=True):
        assert await labels(owner) == {"$private": ("later", None), "$paused": ("needs_you", "your_turn")}
        assert await labels(other) == {"$private": ("needs_you", "your_turn"), "$paused": ("later", None)}
    contexts = private.delivery_contexts + paused.delivery_contexts
    assert [call.owner_user_id for call in contexts] == [owner, owner]
    for call in contexts:
        assert call.target_room_state is not None
        assert call.target_room_state.events["com.example.source", ""] == {"enabled": True}
    assert ctx.client.room_get_state.await_count == 2
    ctx.client.room_get_state_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_workflow_question_probe_does_not_repeat_during_row_hydration() -> None:
    """A root probed during filtering keeps its label during hydration without probing again."""
    ctx = _make_context()
    snapshot = _RoomWorkflow(
        ctx.room_id,
        (1000, frozenset({_AGENT_ID}), {ctx.requester_id}),
        {"$asking": {"workflow": "later"}},
        {"$asking"},
        lambda _tid, ts: {"workflow": "needs_you", "why": "question"} if ts else {"workflow": "later"},
    )
    root = _thread_event(
        "$asking",
        sender=ctx.requester_id,
        latest_reply={"content": _question_prompt(), "origin_server_ts": 999},
    )
    window = await read_room_history_window(ctx, ctx.room_id)
    with patch("mindroom.custom_tools.matrix_room_threads.latest_reply_question_ts", return_value=999) as probe:
        await _check_questions(ctx.client, [root], snapshot, window)
        await _check_questions(ctx.client, [root], snapshot, window, include_idle=True)

    assert snapshot.label("$asking") == {"workflow": "needs_you", "why": "question"}
    probe.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state_read",
    [
        {"return_value": nio.RoomGetStateError(message="boom")},
        {"side_effect": ClientError("down")},
    ],
)
async def test_threads_state_read_failure_is_an_error(state_read: dict[str, object]) -> None:
    """Unknown groups would hide threads silently, so a failed state read fails the call."""
    ctx = _workflow_context([])
    ctx.client.room_get_state = AsyncMock(**state_read)

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([_thread_event("$a")], None, False)):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="all"))

    assert payload["status"] == "error"
    assert payload["action"] == "threads"
    assert "threads" not in payload


_APPROVAL_STORE = "mindroom.custom_tools.matrix_room_threads.get_approval_store"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ([], {"workflow": "needs_you", "why": "approval"}),
        (
            [_tag_event("$t1", "snoozed", _SNOOZE)],
            {"workflow": "later"},
        ),
        ([_tag_event("$t1", "resolved")], {"workflow": "done"}),
    ],
)
async def test_threads_row_waits_on_an_approval(state: list[dict[str, object]], expected: dict[str, object]) -> None:
    """A foreground approval is visible only when the thread is not resolved or snoozed."""
    ctx = _workflow_context(state)
    manager = MagicMock(pending_approval_threads=AsyncMock(return_value={"$t1": 5000}))

    with (
        tool_runtime_context(ctx),
        patch(_MOCK_TARGET, return_value=([_thread_event("$t1")], None, False)),
        patch(_APPROVAL_STORE, return_value=manager),
    ):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="all"))

    row = payload["threads"][0]
    assert {key: row[key] for key in ("workflow", "why") if key in row} == expected
    call = manager.pending_approval_threads.await_args
    assert call.kwargs["room_id"] == "!room:localhost"
    assert "@user:localhost" in call.kwargs["approver_user_ids"]


@pytest.mark.asyncio
async def test_threads_row_waits_on_a_question_only_for_the_thread_starter() -> None:
    """An agent's question in the newest reply counts only in a thread the requester started, when it asks them."""
    ctx = _workflow_context([])
    persist_schedule_writer(ctx.runtime_paths, _AGENT_ID, entity_name="general")
    prompt = _question_prompt()
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    latest_reply = {"sender": _AGENT_ID, "origin_server_ts": now_ms, "content": {"body": "Pick one", **prompt}}
    to_bob = {**latest_reply, "content": {**latest_reply["content"], "com.mindroom.acting_requester": "@bob:localhost"}}
    roots = [
        _thread_event("$mine", sender="@user:localhost", latest_reply=latest_reply),
        _thread_event("$theirs", sender="@alice:localhost", latest_reply=latest_reply),
        _thread_event("$to_bob", sender="@user:localhost", latest_reply=to_bob),
    ]

    with (
        tool_runtime_context(ctx),
        patch(_MOCK_TARGET, return_value=(roots, None, False)),
        patch(_APPROVAL_STORE, return_value=None),
    ):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="all"))

    assert [(row["thread_id"], row["why"]) for row in payload["threads"]] == [
        ("$mine", "question"),
        ("$theirs", "your_turn"),
        ("$to_bob", "your_turn"),
    ]


@pytest.mark.asyncio
async def test_threads_without_an_approval_store_still_lists() -> None:
    """Before the approval domain is ready, rows are labelled from their other facts."""
    ctx = _workflow_context([])

    with (
        tool_runtime_context(ctx),
        patch(_MOCK_TARGET, return_value=([_thread_event("$t1")], None, False)),
        patch(_APPROVAL_STORE, return_value=None),
    ):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="all"))

    assert payload["status"] == "ok"
    assert payload["threads"][0]["why"] == "your_turn"


# --- threads: room_id="all" ---


@pytest.fixture
def real_membership(enforce_turn_authorization: None) -> Iterator[None]:
    """Run the real joined-member check of `room_access_allowed`; only who may talk to the agent is allowed."""
    del enforce_turn_authorization
    with patch("mindroom.custom_tools.attachment_helpers.is_sender_allowed_for_responder", return_value=True):
        yield


def _joined(*user_ids: str) -> MagicMock:
    response = MagicMock(spec=nio.JoinedMembersResponse)
    response.members = [MagicMock(user_id=user_id) for user_id in user_ids]
    return response


def _all_rooms_context(shared_members: object = None, **members: object) -> ToolRuntimeContext:
    """The agent is in three rooms; the requester is in the current room and `!shared`, not in `!private`.

    `members` adds or replaces rooms by their localpart, as their joined-member answer (an exception is raised).
    """
    ctx = _workflow_context([])
    joined = {
        "!room:localhost": _joined("@user:localhost", _AGENT_ID),
        "!shared:localhost": shared_members or _joined("@user:localhost", _AGENT_ID),
        "!private:localhost": _joined(_AGENT_ID),
        **{f"!{name}:localhost": answer for name, answer in members.items()},
    }
    ctx.client.rooms = {room_id: MagicMock() for room_id in joined}

    async def joined_members(room_id: str) -> object:
        if isinstance(answer := joined[room_id], Exception):
            raise answer
        return answer

    ctx.client.joined_members = AsyncMock(side_effect=joined_members)
    ctx.client.room_get_state = AsyncMock(
        side_effect=lambda room_id: _shared_room_state(room_id),
    )
    return ctx


def _pages(pages: dict[str, object]) -> AsyncMock:
    """Answer `get_room_threads_listing` per room; an exception value is raised."""

    async def page(_client: object, room_id: str, *, paginate: bool = True, **_kwargs: object) -> object:
        result = pages.get(room_id, ([], None))
        if isinstance(result, Exception):
            raise result
        assert isinstance(result, tuple)
        roots, token = result
        return roots, token if paginate else None, token is not None

    return AsyncMock(side_effect=page)


def _mock_room_pages(pages: AsyncMock) -> AbstractContextManager[AsyncMock]:
    """Script paginated and one-shot room listings at their shared reader."""
    return patch(_MOCK_TARGET, new=pages)


def _read_rooms(mock: AsyncMock) -> set[str]:
    return {call.args[1] for call in mock.await_args_list}


_ONE_ROOT_EACH = {
    "!room:localhost": ([_thread_event("$here", ts=3000)], None),
    "!shared:localhost": ([_thread_event("$there", ts=2000)], None),
    "!private:localhost": ([_thread_event("$secret", ts=1000)], None),
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize(
    ("target", "workflow", "mode"),
    [(None, "needs_you", "thread"), (None, "all", "room"), ("all", "all", "thread")],
)
async def test_workflow_thread_listing_reuses_state_and_masks_cross_room_standalone(
    target: str | None,
    workflow: str,
    mode: str,
) -> None:
    """Read state once per shared room, gate standalone roots, and never preview cross-room ciphertext."""
    ctx = _all_rooms_context()
    client = ctx.client
    client.access_token = "test-token"  # noqa: S105
    client.room_get_state.side_effect = lambda room_id: _shared_room_state(
        room_id=room_id,
        events=[{"type": ROOM_THREAD_MODE_EVENT_TYPE, "state_key": "", "content": {"mode": mode}}],
    )
    native = {**_thread_event("$native", reply_count=1).source, "room_id": ctx.room_id, "content": {}}
    native["unsigned"]["m.relations"]["m.thread"]["latest_event"] = {"origin_server_ts": 1200}
    here = _thread_event("$alert", body="An unresolved alert", ts=2000).source
    there = _encrypted_wire_event("$encrypted", sender="@alice:localhost", ts=3000)
    _install_fake_megolm_decrypt(
        client,
        {"$encrypted": {"msgtype": "m.text", "body": "PRIVATE"}},
        expected_room_ids={"!shared:localhost"},
    )

    async def send(response_class: type, _method: str, path: str, response_data: tuple[str]) -> object:
        (room_id,) = response_data
        assert room_id in {ctx.room_id, "!shared:localhost"}
        if "/messages?" in path:
            assert mode == "thread"
            wire = {"chunk": [here if room_id == ctx.room_id else there], "start": "head"}
        else:
            wire = {"chunk": [native] if room_id == ctx.room_id else []}
        return response_class.from_dict(wire, room_id)

    client._send = AsyncMock(side_effect=send)
    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=None):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id=target, workflow=workflow))

    expected = [("$native", "")]
    if mode == "thread":
        expected.insert(0, ("$alert", "An unresolved alert"))
    if target == "all":
        expected.insert(0, ("$encrypted", "[encrypted]"))
    assert payload["status"] == "ok"
    assert [(row["thread_id"], row["body_preview"]) for row in payload["threads"]] == expected
    assert all(row["why"] == "your_turn" for row in payload["threads"])
    stripped = payload["threads"][-1]
    assert (stripped["timestamp"], stripped["latest_activity_ts"], stripped["reply_count"]) == (1000, 1200, 1)
    wanted_rooms = [ctx.room_id, "!shared:localhost"] if target == "all" else [ctx.room_id]
    assert sorted(call.args[0] for call in client.room_get_state.await_args_list) == sorted(wanted_rooms)
    client.room_get_event.assert_not_awaited()
    client.room_get_state_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("replied", [False, True])
async def test_threads_preview_uses_the_live_buffered_root(replied: bool) -> None:
    """A buffered root is fetched before the tool renders its latest edit or reply count."""
    ctx = _workflow_context([])
    ctx.client.access_token = "test-token"  # noqa: S105
    root = _thread_event("$buffered", sender="@editor:localhost", body="Original").source
    relations = (
        {"m.thread": {"count": 3, "latest_event": {"origin_server_ts": 3000}}}
        if replied
        else {"m.replace": _make_bundled_replacement(event_id="$buffered", body="Edited")}
    )
    first = _thread_event("$first", ts=2000).source

    async def send(response_class: type, _method: str, path: str, response_data: tuple[str]) -> object:
        if "/event/" in path:
            assert path.split("?", maxsplit=1)[0].endswith("buffered")
            wire = {**root, "unsigned": {"m.relations": relations}}
        else:
            wire = {"chunk": [first, root], "start": "head"} if "/messages?" in path else {"chunk": []}
        return response_class.from_dict(wire, *response_data)

    ctx.client._send = AsyncMock(side_effect=send)
    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=None):
        tool = MatrixRoomTools()
        first_page = json.loads(await tool.matrix_room(action="threads", workflow="all", limit=1))
        assert [row["thread_id"] for row in first_page["threads"]] == ["$first"]
        assert ctx.client._send.await_count == 2
        next_page = json.loads(
            await tool.matrix_room(action="threads", workflow="all", limit=1, page_token=first_page["next_token"]),
        )
    (row,) = next_page["threads"]
    assert row["thread_id"] == "$buffered"
    assert row["body_preview"] == ("Original" if replied else "Edited")
    assert row["reply_count"] == (3 if replied else 0)
    if replied:
        assert row["latest_activity_ts"] == 3000
    assert ctx.client._send.await_count == 3


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_reports_more_without_storing_unreachable_cursors() -> None:
    """A per-room overfull buffer affects has_more, not the shared cursor cache."""
    ctx = _all_rooms_context()
    ctx.client.access_token = "test-token"  # noqa: S105

    async def send(response_class: type, _method: str, path: str, response_data: tuple[str]) -> object:
        (room_id,) = response_data
        chunk = []
        if "/messages?" in path and room_id == ctx.room_id:
            chunk = [_thread_event("$first", ts=2000).source, _thread_event("$buffered").source]
        return response_class.from_dict({"chunk": chunk, "start": "head"}, room_id)

    ctx.client._send = AsyncMock(side_effect=send)
    cached = tuple(room_thread_reads._THREAD_CURSORS)
    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=None):
        result = json.loads(
            await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow="all", limit=1),
        )
    assert [row["thread_id"] for row in result["threads"]] == ["$first"]
    assert result["has_more"] is True
    assert result["next_token"] is None
    assert tuple(room_thread_reads._THREAD_CURSORS) == cached


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize("workflow", ["working", "later"])
async def test_threads_all_rooms_closed_bucket_only_scans_rooms_with_candidates(workflow: str) -> None:
    """Search a candidate room past its first page, without walking irrelevant or private rooms."""
    ctx = _all_rooms_context()
    candidate = "$busy" if workflow == "working" else "$snoozed"
    state = [_tag_event(candidate, "snoozed", _SNOOZE)] if workflow == "later" else []
    ctx.client.room_get_state.side_effect = lambda room_id: _shared_room_state(
        events=state if room_id == ctx.room_id else [],
        room_id=room_id,
    )
    counts = _serve_workflow_pages(
        ctx,
        {
            (ctx.room_id, None): ([_thread_event("$irrelevant")], "older"),
            (ctx.room_id, "older"): ([_thread_event(candidate)], "unread"),
        },
    )
    cached = tuple(room_thread_reads._THREAD_CURSORS)
    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=None):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow=workflow))
    assert [(row["room_id"], row["thread_id"]) for row in payload["threads"]] == [(ctx.room_id, candidate)]
    assert not payload["has_more"]
    assert payload["next_token"] is None
    assert counts == {ctx.room_id: 2}
    # Only the candidate room scans history, and only in the first pass.
    calls = ctx.client._send.await_args_list
    assert [urlsplit(call.args[2]).path.rpartition("/")[2] for call in calls] == ["threads", "messages", "threads"]
    assert all(call.kwargs["response_data"] == (ctx.room_id,) for call in calls)
    assert tuple(room_thread_reads._THREAD_CURSORS) == cached


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize("workflow", ["needs_you", "later"])
async def test_threads_all_rooms_shares_extra_page_budget(workflow: str) -> None:
    """Three busy rooms share twenty extra pages fairly, with no saved per-room cursors."""
    ctx = _all_rooms_context(third=_joined("@user:localhost", _AGENT_ID))
    rooms = [ctx.room_id, "!shared:localhost", "!third:localhost"]
    state = [_ROOM_MODE_STATE, _tag_event("$done", "resolved")]
    if workflow == "later":
        state += [_tag_event("$match", "snoozed", _SNOOZE), _tag_event("$unseen", "snoozed", _SNOOZE)]
    ctx.client.room_get_state.side_effect = lambda room_id: _shared_room_state(events=state, room_id=room_id)
    pages = {
        (room_id, str(i) if i else None): (
            [_thread_event("$match" if room_id == ctx.room_id and i == 1 else "$done")],
            str(i + 1),
        )
        for room_id in rooms
        for i in range(10)
    }
    counts = _serve_workflow_pages(ctx, pages)
    cached = tuple(room_thread_reads._THREAD_CURSORS)
    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=None):
        payload = json.loads(
            await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow=workflow, limit=2),
        )
    assert [(row["room_id"], row["thread_id"]) for row in payload["threads"]] == [(ctx.room_id, "$match")]
    assert payload["has_more"]
    assert payload["next_token"] is None
    assert sorted(counts.values()) == [7, 8, 8]
    assert ctx.client.room_get_state.await_count == 3
    assert tuple(room_thread_reads._THREAD_CURSORS) == cached


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize("workflow", ["working", "later", "needs_you"])
async def test_threads_all_rooms_keeps_first_pass_rows_when_top_up_is_rate_limited(workflow: str) -> None:
    """A second-pass failure is reported without erasing the room's first page or remaining history."""
    ctx = _all_rooms_context()
    shared = "!shared:localhost"
    candidates = {ctx.room_id: frozenset({"$here", "$unseen"}), shared: frozenset({"$there"})}
    if workflow == "working":
        bot = MagicMock(active_working_thread_ids_for_room=lambda room_id: candidates.get(room_id, frozenset()))
        ctx = replace(ctx, orchestrator=MagicMock(agent_bots={"general": bot}))
    ctx.client.room_get_state.side_effect = lambda room_id: _shared_room_state(
        events=[
            _ROOM_MODE_STATE,
            *(_tag_event(tid, "snoozed", _SNOOZE) for tid in candidates[room_id] if workflow == "later"),
        ],
        room_id=room_id,
    )
    limited = RoomThreadsError(message="slow down", status_code="M_LIMIT_EXCEEDED", retry_after_ms=5000)
    counts = _serve_workflow_pages(
        ctx,
        {
            (ctx.room_id, None): ([_thread_event("$here", ts=3000)], "older"),
            (ctx.room_id, "older"): limited,
            (shared, None): ([_thread_event("$there")], None if workflow == "needs_you" else "unnecessary"),
        },
    )
    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=None):
        payload = json.loads(
            await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow=workflow, limit=2),
        )
    assert [row["thread_id"] for row in payload["threads"]] == ["$here", "$there"]
    assert payload["failed_room_ids"] == [ctx.room_id]
    assert payload["retry_after_ms"] == 5000
    assert payload["has_more"] is True
    assert payload["next_token"] is None
    assert counts == {ctx.room_id: 2, shared: 1}


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize("limit", [1, 2])
async def test_threads_all_rooms_later_prefers_newer_native_roots_from_second_pass(limit: int) -> None:
    """An older standalone root found on pass one must not displace a newer match from pass two."""
    ctx = _all_rooms_context(shared_members=_joined(_AGENT_ID))
    roots = ["$newest", "$newer", "$standalone"]
    ctx.client.room_get_state.side_effect = lambda room_id: _shared_room_state(
        events=[_tag_event(tid, "snoozed", _SNOOZE) for tid in roots],
        room_id=room_id,
    )
    _serve_workflow_pages(
        ctx,
        {
            (ctx.room_id, None): (
                [_thread_event(f"$not-snoozed-{i}", ts=4100 - i, reply_count=1) for i in range(100)],
                "older",
            ),
            (ctx.room_id, "older"): (
                [_thread_event("$newest", ts=3000, reply_count=1), _thread_event("$newer", ts=2000, reply_count=1)],
                None,
            ),
        },
        messages={(ctx.room_id, None): ([_thread_event("$standalone", ts=1000)], None)},
    )
    tool = MatrixRoomTools()
    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=None):
        cross_room = json.loads(await tool.matrix_room(action="threads", room_id="all", workflow="later", limit=limit))
        named_room = json.loads(
            await tool.matrix_room(action="threads", room_id=ctx.room_id, workflow="later", limit=limit),
        )
    assert [row["thread_id"] for row in named_room["threads"]] == roots[:limit]
    assert [row["thread_id"] for row in cross_room["threads"]] == roots[:limit]
    assert cross_room["has_more"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize("has_replies", [True, False], ids=["native-only", "native-exhausted"])
async def test_threads_all_rooms_full_page_skips_unneeded_second_pass(*, has_replies: bool) -> None:
    """A full native page or exhausted native history does not trigger a second pass."""
    ctx = _all_rooms_context(shared_members=_joined(_AGENT_ID))
    ctx.client.room_get_state.side_effect = lambda room_id: _shared_room_state(
        events=[_tag_event(tid, "snoozed", _SNOOZE) for tid in ("$here", "$unseen")],
        room_id=room_id,
    )
    root = _thread_event("$here", reply_count=int(has_replies))
    counts = _serve_workflow_pages(
        ctx,
        {(ctx.room_id, None): ([root], "older") if has_replies else ([], None)},
        messages={(ctx.room_id, None): ([] if has_replies else [root], None)},
    )
    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=None):
        payload = json.loads(
            await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow="later", limit=1),
        )
    (row,) = payload["threads"]
    assert row["thread_id"] == "$here"
    assert type(row["reply_count"]) is int
    assert row["reply_count"] == int(has_replies)
    assert payload["has_more"] is has_replies
    assert counts == {ctx.room_id: 1}
    assert "failed_room_ids" not in payload


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_later_finds_standalone_root_on_third_history_page() -> None:
    """The cross-room native-page budget must not truncate the initial standalone-root scan."""
    ctx = _all_rooms_context()
    tags = [_tag_event("$resolved", "resolved"), _tag_event("$snoozed", "snoozed", _SNOOZE)]
    ctx.client.room_get_state.side_effect = lambda room_id: _shared_room_state(
        events=tags if room_id == ctx.room_id else [],
        room_id=room_id,
    )

    def replies(start: int) -> list[nio.Event]:
        events: list[nio.Event] = [_thread_event(f"$reply-{i}", ts=1300 - i) for i in range(start, start + 100)]
        for event in events:
            event.source["content"]["m.relates_to"] = {"rel_type": "m.thread", "event_id": "$resolved"}
        return events

    _serve_workflow_pages(
        ctx,
        {(ctx.room_id, None): ([_thread_event("$resolved", reply_count=200)], None)},
        messages={
            (ctx.room_id, None): (replies(0), "second"),
            (ctx.room_id, "second"): (replies(100), "third"),
            (ctx.room_id, "third"): ([_thread_event("$snoozed")], None),
        },
    )
    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=None):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow="later"))
    assert [row["thread_id"] for row in payload["threads"]] == ["$snoozed"]
    assert not payload["has_more"]
    history_reads = [
        parse_qs(urlsplit(call.args[2]).query).get("from", [None])[0]
        for call in ctx.client._send.await_args_list
        if "/messages?" in call.args[2]
    ]
    assert history_reads == [None, "second", "third"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_skips_rooms_the_requester_is_not_in() -> None:
    """A room the agent is in and the requester is not is never read."""
    ctx = _all_rooms_context()
    pages = _pages(_ONE_ROOT_EACH)

    with tool_runtime_context(ctx), _mock_room_pages(pages):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow="all"))

    assert payload["status"] == "ok"
    assert payload["room_id"] == "all"
    assert [(row["thread_id"], row["room_id"]) for row in payload["threads"]] == [
        ("$here", "!room:localhost"),
        ("$there", "!shared:localhost"),
    ]
    assert "failed_room_ids" not in payload
    assert "!private:localhost" not in _read_rooms(pages) | {
        c.args[0] for c in ctx.client.room_get_state.await_args_list
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_treats_an_unreadable_membership_as_not_shared() -> None:
    """A room whose member list cannot be read counts as not shared, not as failed."""
    ctx = _all_rooms_context(shared_members=nio.JoinedMembersError(message="boom"))

    with tool_runtime_context(ctx), _mock_room_pages(_pages(_ONE_ROOT_EACH)):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all"))

    assert [row["room_id"] for row in payload["threads"]] == ["!room:localhost"]
    assert "failed_room_ids" not in payload


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize(("limit", "expected"), [(None, ["$asked", "$new", "$old"]), (2, ["$asked", "$new"])])
async def test_threads_all_rooms_puts_waiting_rows_first_then_newest(limit: int | None, expected: list[str]) -> None:
    """Rows that wait on an approval lead, then the newest activity; the cut sets has_more."""
    ctx = _all_rooms_context()
    _serve_workflow_pages(
        ctx,
        {
            (ctx.room_id, None): ([_thread_event("$new", ts=9000)], None),
            ("!shared:localhost", None): ([_thread_event("$old", ts=5000), _thread_event("$asked", ts=1000)], None),
        },
    )
    approvals = {"!shared:localhost": {"$asked": 1}}
    manager = MagicMock(
        pending_approval_threads=AsyncMock(side_effect=lambda *, room_id, **_: approvals.get(room_id, {})),
    )

    with tool_runtime_context(ctx), patch(_APPROVAL_STORE, return_value=manager):
        payload = json.loads(
            await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow="needs_you", limit=limit),
        )

    assert [row["thread_id"] for row in payload["threads"]] == expected
    assert payload["has_more"] is (limit == 2)


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_reports_more_when_a_room_has_older_threads() -> None:
    """A room with older threads makes has_more true, but there is no cross-room token."""
    ctx = _all_rooms_context()
    pages = _pages({"!shared:localhost": ([_thread_event("$there")], _THREAD_PAGE_TOKEN)})

    with tool_runtime_context(ctx), _mock_room_pages(pages):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all"))

    assert payload["has_more"] is True
    assert payload["next_token"] is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_names_a_room_it_could_not_read() -> None:
    """A failing room is named and the other rooms are still listed."""
    ctx = _all_rooms_context()
    pages = _pages({**_ONE_ROOT_EACH, "!shared:localhost": RoomThreadsPageError(response="boom")})

    with tool_runtime_context(ctx), _mock_room_pages(pages):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow="all"))

    assert payload["status"] == "ok"
    assert [row["thread_id"] for row in payload["threads"]] == ["$here"]
    assert payload["failed_room_ids"] == ["!shared:localhost"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_refuses_a_page_token() -> None:
    """Paging happens in one named room."""
    ctx = _all_rooms_context()
    pages = _pages(_ONE_ROOT_EACH)

    with tool_runtime_context(ctx), _mock_room_pages(pages):
        payload = json.loads(
            await MatrixRoomTools().matrix_room(action="threads", room_id="all", page_token=_THREAD_PAGE_TOKEN),
        )

    assert payload["status"] == "error"
    assert "page_token" in payload["message"]
    pages.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_reads_summaries_only_for_returned_rows() -> None:
    """Summaries are read after the cut, in each returned row's own room."""
    ctx = _all_rooms_context()
    pages = _pages(
        {
            "!room:localhost": ([_thread_event("$a", ts=3000)], None),
            "!shared:localhost": ([_thread_event("$b", ts=2000), _thread_event("$c", ts=1000)], None),
        },
    )

    with (
        tool_runtime_context(ctx),
        _mock_room_pages(pages),
        patch(
            "mindroom.custom_tools.matrix_room_threads.current_thread_summary",
            new=AsyncMock(return_value=None),
        ) as summary,
    ):
        await MatrixRoomTools().matrix_room(action="threads", room_id="all", limit=2, include_summaries=True)

    assert sorted(call.args[1:3] for call in summary.await_args_list) == [
        ("!room:localhost", "$a"),
        ("!shared:localhost", "$b"),
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_all_is_a_room_only_for_threads() -> None:
    """Other actions treat `all` as an unknown room."""
    ctx = _all_rooms_context()

    with tool_runtime_context(ctx):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="members", room_id="all"))

    assert payload["status"] == "error"
    assert "Unknown room" in payload["message"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_counts_one_rate_limited_action() -> None:
    """An `all` call counts once, with the rate limit checked before page-token validation."""
    ctx = _all_rooms_context()

    with (
        patch.object(MatrixRoomTools, "_RATE_LIMIT_MAX_ACTIONS", 1),
        patch.object(MatrixRoomTools, "_RATE_LIMIT_WINDOW_SECONDS", 60.0),
        tool_runtime_context(ctx),
        _mock_room_pages(_pages(_ONE_ROOT_EACH)),
    ):
        first = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all"))
        second = json.loads(
            await MatrixRoomTools().matrix_room(action="threads", room_id="all", page_token=_THREAD_PAGE_TOKEN),
        )

    assert first["status"] == "ok"
    assert second["status"] == "error"
    assert "Rate limit exceeded" in second["message"]


def test_all_rooms_extra_page_budgets() -> None:
    """Extra pages are capped per room and shared evenly, favoring earlier rooms on ties."""
    assert _extra_page_budgets(0) == []
    assert _extra_page_budgets(1) == [9]
    assert _extra_page_budgets(3) == [7, 7, 6]
    assert _extra_page_budgets(21) == [1] * 20


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize("workflow", [None, "all"])
async def test_threads_all_rooms_reads_the_invoking_room_only_while_the_requester_is_joined(
    workflow: str | None,
) -> None:
    """The room the request came from is listed only if its member list still holds the requester."""
    ctx = _all_rooms_context(room=_joined(_AGENT_ID))
    pages = _pages(_ONE_ROOT_EACH)

    with tool_runtime_context(ctx), _mock_room_pages(pages):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow=workflow))

    assert [row["room_id"] for row in payload["threads"]] == ["!shared:localhost"]
    read = _read_rooms(pages) | {call.args[0] for call in ctx.client.room_get_state.await_args_list}
    assert read <= {"!shared:localhost"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
@pytest.mark.parametrize("workflow", [None, "all"])
async def test_threads_all_rooms_skips_a_contact_room_its_owner_has_not_joined(workflow: str | None) -> None:
    """A contact room open to its invited owner by name is not listed until the owner joins it."""
    ctx = _all_rooms_context(contact=_joined(_AGENT_ID))
    record = MagicMock()
    record.party.return_value.owner = "@user:localhost"
    pages = _pages({"!contact:localhost": ([_thread_event("$contact")], None)})

    with (
        tool_runtime_context(ctx),
        _mock_room_pages(pages),
        patch(
            "mindroom.custom_tools.attachment_helpers.contact_room",
            side_effect=lambda _config, _paths, room_id, _agent: (
                (record, "a") if room_id == "!contact:localhost" else None
            ),
        ),
    ):
        assert await room_access_allowed(ctx, "!contact:localhost", contact_room_ok=True)
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow=workflow))

    assert payload["threads"] == []
    assert "!contact:localhost" not in _read_rooms(pages)


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_omits_a_room_whose_membership_read_times_out() -> None:
    """A room whose membership cannot be proven is left out silently, never named as failed."""
    ctx = _all_rooms_context(shared_members=TimeoutError("slow"))

    with tool_runtime_context(ctx), _mock_room_pages(_pages(_ONE_ROOT_EACH)):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow="all"))

    assert [row["thread_id"] for row in payload["threads"]] == ["$here"]
    assert "failed_room_ids" not in payload


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_skips_bad_records_and_fails_only_the_room_that_broke() -> None:
    """Malformed state records are skipped; a room whose approval journal read fails is named, the others listed."""
    ctx = _all_rooms_context()
    garbage = [
        {"type": "org.example.unrelated", "content": "opaque"},
        {"type": "com.mindroom.thread.tags", "state_key": ["$here"], "content": []},
    ]
    states = {
        "!room:localhost": [*garbage, _tag_event("$here", "resolved")],
        "!shared:localhost": [],
    }
    ctx.client.room_get_state = AsyncMock(
        side_effect=lambda room_id: _shared_room_state(events=states[room_id], room_id=room_id),
    )

    async def approvals(*, room_id: str, **_kwargs: object) -> dict[str | None, int]:
        if room_id == "!shared:localhost":
            msg = "journal unavailable"
            raise RuntimeError(msg)
        return {}

    manager = MagicMock(pending_approval_threads=AsyncMock(side_effect=approvals))
    with (
        tool_runtime_context(ctx),
        _mock_room_pages(_pages(_ONE_ROOT_EACH)),
        patch(_APPROVAL_STORE, return_value=manager),
    ):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow="all"))

    assert [(row["thread_id"], row["workflow"]) for row in payload["threads"]] == [("$here", "done")]
    assert payload["failed_room_ids"] == ["!shared:localhost"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_reads_previews_only_for_returned_rows() -> None:
    """Rows are ranked and cut across rooms before any preview is read."""
    ctx = _all_rooms_context()
    pages = _pages(
        {
            "!room:localhost": ([_thread_event("$a", ts=3000), _thread_event("$b", ts=1000)], None),
            "!shared:localhost": ([_thread_event("$c", ts=2000)], None),
        },
    )

    with (
        tool_runtime_context(ctx),
        _mock_room_pages(pages),
        patch(
            "mindroom.custom_tools.matrix_room_threads.thread_root_body_preview",
            new=AsyncMock(return_value="preview"),
        ) as mock_preview,
    ):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all", limit=2))

    assert [row["thread_id"] for row in payload["threads"]] == ["$a", "$c"]
    assert [call.args[0].event_id for call in mock_preview.await_args_list] == ["$a", "$c"]


@pytest.mark.asyncio
async def test_threads_state_read_keeps_the_homeservers_retry_hint() -> None:
    """A rate-limited state read reports its errcode and retry time as a rate-limited page read does."""
    ctx = _workflow_context([])
    ctx.client.room_get_state = AsyncMock(
        return_value=nio.RoomGetStateError(message="slow down", status_code="M_LIMIT_EXCEEDED", retry_after_ms=5000),
    )

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=([_thread_event("$a")], None, False)):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="needs_you"))

    assert payload["status"] == "error"
    assert payload["errcode"] == "M_LIMIT_EXCEEDED"
    assert payload["retry_after_ms"] == 5000


@pytest.mark.asyncio
async def test_threads_without_workflow_lets_a_preview_transport_error_through() -> None:
    """Without `workflow` a listing fails as before: a transport error while reading a preview is not caught."""
    ctx = _make_context()

    with (
        tool_runtime_context(ctx),
        patch(_MOCK_TARGET, return_value=([_thread_event("$a")], None, False)),
        patch(
            "mindroom.custom_tools.matrix_room_threads.thread_root_body_preview",
            new=AsyncMock(side_effect=ClientError("down")),
        ),
        pytest.raises(ClientError),
    ):
        await MatrixRoomTools().matrix_room(action="threads")
    ctx.client.room_get_state.assert_awaited_once_with(ctx.room_id)


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_keeps_rows_when_one_rows_preview_or_summary_fails() -> None:
    """A preview or summary read that fails after the cut drops only that row's preview or summary."""
    ctx = _all_rooms_context()

    async def preview(event: nio.Event, **_kwargs: object) -> str:
        if event.event_id == "$there":
            raise ClientError
        return "preview"

    async def summary(_client: object, _room_id: str, thread_id: str, **_kwargs: object) -> None:
        if thread_id == "$there":
            raise ClientError

    with (
        tool_runtime_context(ctx),
        _mock_room_pages(_pages(_ONE_ROOT_EACH)),
        patch("mindroom.custom_tools.matrix_room_threads.thread_root_body_preview", new=AsyncMock(side_effect=preview)),
        patch("mindroom.custom_tools.matrix_room_threads.current_thread_summary", new=AsyncMock(side_effect=summary)),
    ):
        payload = json.loads(
            await MatrixRoomTools().matrix_room(action="threads", room_id="all", include_summaries=True),
        )

    assert payload["status"] == "ok"
    assert [(row["thread_id"], row["body_preview"]) for row in payload["threads"]] == [
        ("$here", "preview"),
        ("$there", ""),
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_all_rooms_keeps_a_failed_rooms_retry_hint() -> None:
    """A rate-limited room's retry hint survives in the merged listing."""
    ctx = _all_rooms_context()
    limited = RoomThreadsPageError(response="slow down", errcode="M_LIMIT_EXCEEDED", retry_after_ms=5000)

    with tool_runtime_context(ctx), _mock_room_pages(_pages({**_ONE_ROOT_EACH, "!shared:localhost": limited})):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow="all"))

    assert payload["failed_room_ids"] == ["!shared:localhost"]
    assert payload["retry_after_ms"] == 5000


@pytest.mark.asyncio
async def test_threads_named_room_reports_an_unreadable_approval_journal() -> None:
    """An approval journal that cannot be read gives the tool's error payload, not an exception."""
    ctx = _workflow_context([])
    manager = MagicMock(pending_approval_threads=AsyncMock(side_effect=RuntimeError("journal unavailable")))

    with (
        tool_runtime_context(ctx),
        patch(_MOCK_TARGET, return_value=([_thread_event("$a")], None, False)),
        patch(_APPROVAL_STORE, return_value=manager),
    ):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="all"))

    assert payload["status"] == "error"
    assert payload["action"] == "threads"
    assert "threads" not in payload


def _encrypted_wire_event(
    event_id: str,
    *,
    sender: str,
    ts: int,
    unsigned: dict[str, object] | None = None,
    relates_to: dict[str, object] | None = None,
    room_id: str | None = None,
) -> dict[str, object]:
    content: dict[str, object] = {
        "algorithm": "m.megolm.v1.aes-sha2",
        "ciphertext": f"cipher-{event_id}",
        "device_id": "DEV1",
        "sender_key": "curve25519-key",
        "session_id": f"sess-{event_id}",
    }
    if relates_to is not None:
        content["m.relates_to"] = relates_to
    raw: dict[str, object] = {
        "type": "m.room.encrypted",
        "event_id": event_id,
        "sender": sender,
        "origin_server_ts": ts,
        "content": content,
    }
    if room_id is not None:
        raw["room_id"] = room_id
    if unsigned is not None:
        raw["unsigned"] = unsigned
    return raw


def _install_fake_megolm_decrypt(
    client: AsyncMock,
    plaintexts: dict[str, dict[str, object]],
    *,
    expected_room_ids: set[str] | None = None,
) -> MagicMock:
    """Install a decrypt_event double that mirrors nio: requires room_id and strips unsigned."""
    allowed_rooms = expected_room_ids or {"!room:localhost"}
    client.olm = MagicMock()

    def _decrypt(event: nio.MegolmEvent) -> nio.Event:
        if not event.room_id or event.room_id not in allowed_rooms:
            msg = f"Unexpected room_id {event.room_id!r}"
            raise nio.EncryptionError(msg)
        content = plaintexts.get(event.event_id)
        if content is None:
            msg = f"Missing Megolm session for {event.event_id}"
            raise nio.EncryptionError(msg)
        decrypted_content = dict(content)
        wire_relates = event.source.get("content", {}).get("m.relates_to")
        if "m.relates_to" not in decrypted_content and isinstance(wire_relates, dict):
            decrypted_content["m.relates_to"] = wire_relates
        parsed = nio.Event.parse_event(
            {
                "type": "m.room.message",
                "event_id": event.event_id,
                "sender": event.sender,
                "origin_server_ts": event.server_timestamp,
                "content": decrypted_content,
            },
        )
        assert isinstance(parsed, nio.Event)
        parsed.decrypted = True
        return parsed

    client.decrypt_event = MagicMock(side_effect=_decrypt)
    return client.decrypt_event


def _question_prompt() -> dict[str, object]:
    return interactive_prompt_content(
        InteractivePrompt(
            creator_agent="general",
            question_text="Pick one",
            options={"👍": "a", "1": "a"},
            option_labels={"👍": "A", "1": "A"},
            source_event_id="$src",
        ),
    )


def _encrypted_root(
    event_id: str,
    *,
    sender: str = "@user:localhost",
    ts: int = 1000,
    latest_event: dict[str, object] | None = None,
    bundled_edit: dict[str, object] | None = None,
    room_id: str | None = None,
) -> nio.MegolmEvent:
    relations: dict[str, object] = {}
    if latest_event is not None:
        relations["m.thread"] = {"count": 1, "latest_event": latest_event}
    if bundled_edit is not None:
        relations["m.replace"] = bundled_edit
    raw = _encrypted_wire_event(
        event_id,
        sender=sender,
        ts=ts,
        unsigned={"m.relations": relations} if relations else None,
        room_id=room_id,
    )
    parsed = nio.Event.parse_event(raw)
    assert isinstance(parsed, nio.MegolmEvent)
    return parsed


_ENCRYPTION_STATE = {"type": "m.room.encryption", "state_key": "", "content": {"algorithm": "m.megolm.v1.aes-sha2"}}


@pytest.mark.asyncio
async def test_threads_encrypted_latest_event_question_streamed_edit_missing_key_and_human_reply() -> None:
    """Encrypted threads detect questions from latest_event and bundled encrypted edits, failing closed and skipping human decrypts."""
    ctx = _workflow_context([_ENCRYPTION_STATE])
    persist_schedule_writer(ctx.runtime_paths, _AGENT_ID, entity_name="general")
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    prompt = _question_prompt()

    direct_q = _encrypted_wire_event("$q_direct", sender=_AGENT_ID, ts=now_ms)
    streamed_edit = _encrypted_wire_event(
        "$q_edit",
        sender=_AGENT_ID,
        ts=now_ms + 10,
        relates_to={"rel_type": "m.replace", "event_id": "$q_stream"},
    )
    streamed_q = _encrypted_wire_event(
        "$q_stream",
        sender=_AGENT_ID,
        ts=now_ms,
        unsigned={"m.relations": {"m.replace": streamed_edit}},
    )
    unreadable_edit = _encrypted_wire_event(
        "$q_bad_edit",
        sender=_AGENT_ID,
        ts=now_ms + 10,
        relates_to={"rel_type": "m.replace", "event_id": "$q_edited_unreadable"},
    )
    edited_unreadable = _encrypted_wire_event(
        "$q_edited_unreadable",
        sender=_AGENT_ID,
        ts=now_ms,
        unsigned={"m.relations": {"m.replace": unreadable_edit}},
    )
    missing_key_q = _encrypted_wire_event("$q_missing", sender=_AGENT_ID, ts=now_ms)
    human_reply = _encrypted_wire_event("$human_reply", sender="@user:localhost", ts=now_ms)

    decrypt_mock = _install_fake_megolm_decrypt(
        ctx.client,
        {
            "$t_direct": {"msgtype": "m.text", "body": "Direct thread"},
            "$t_stream": {"msgtype": "m.text", "body": "Streamed thread"},
            "$t_missing_edit": {"msgtype": "m.text", "body": "Unreadable edit thread"},
            "$t_missing_reply": {"msgtype": "m.text", "body": "Missing key thread"},
            "$t_human": {"msgtype": "m.text", "body": "Human answered thread"},
            "$q_direct": {"msgtype": "m.text", "body": "Pick one", **prompt},
            "$q_stream": {"msgtype": "m.text", "body": "Thinking..."},
            "$q_edit": {
                "msgtype": "m.text",
                "body": "* Pick one",
                "m.new_content": {
                    "msgtype": "m.text",
                    "body": "Pick one",
                    "com.mindroom.acting_requester": "@user:localhost",
                    **prompt,
                },
            },
            "$q_edited_unreadable": {"msgtype": "m.text", "body": "Pick one", **prompt},
        },
    )
    roots = [
        _encrypted_root("$t_direct", latest_event=direct_q),
        _encrypted_root("$t_stream", latest_event=streamed_q),
        _encrypted_root("$t_missing_edit", latest_event=edited_unreadable),
        _encrypted_root("$t_missing_reply", latest_event=missing_key_q),
        _encrypted_root("$t_human", latest_event=human_reply),
    ]

    with (
        tool_runtime_context(ctx),
        patch(_MOCK_TARGET, return_value=(roots, None, False)),
        patch(_APPROVAL_STORE, return_value=None),
    ):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="all"))

    assert payload["status"] == "ok"
    assert [(row["thread_id"], row["why"]) for row in payload["threads"]] == [
        ("$t_direct", "question"),
        ("$t_stream", "question"),
        ("$t_missing_edit", "your_turn"),
        ("$t_missing_reply", "your_turn"),
        ("$t_human", "your_turn"),
    ]
    decrypted_ids = [call.args[0].event_id for call in decrypt_mock.call_args_list]
    assert "$human_reply" not in decrypted_ids
    ctx.client.room_get_event_relations.assert_not_called()


@pytest.mark.asyncio
async def test_threads_encrypted_title_notice_backwalk() -> None:
    """When an encrypted title notice shadows a question, one bounded /relations walk finds it and stops at limit without a second page."""
    ctx = _workflow_context([_ENCRYPTION_STATE])
    persist_schedule_writer(ctx.runtime_paths, _AGENT_ID, entity_name="general")
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    prompt = _question_prompt()
    title_content = {
        "msgtype": "m.notice",
        "body": "Thread title",
        "io.mindroom.thread_summary": {"version": 1, "summary": "Thread title"},
    }

    notice_q = _encrypted_wire_event("$notice_q", sender=_AGENT_ID, ts=now_ms)
    notice_answered = _encrypted_wire_event("$notice_answered", sender=_AGENT_ID, ts=now_ms)
    notice_unreadable = _encrypted_wire_event("$notice_unreadable", sender=_AGENT_ID, ts=now_ms)

    q_edit = _encrypted_wire_event(
        "$walk_q_edit",
        sender=_AGENT_ID,
        ts=now_ms - 10,
        relates_to={"rel_type": "m.replace", "event_id": "$walk_q"},
    )
    walk_q = nio.Event.parse_event(
        _encrypted_wire_event(
            "$walk_q",
            sender=_AGENT_ID,
            ts=now_ms - 20,
            unsigned={"m.relations": {"m.replace": q_edit}},
        ),
    )
    walk_human = nio.Event.parse_event(_encrypted_wire_event("$walk_human", sender="@user:localhost", ts=now_ms - 15))
    walk_unreadable = nio.Event.parse_event(_encrypted_wire_event("$walk_missing", sender=_AGENT_ID, ts=now_ms - 15))
    walk_older_q = nio.Event.parse_event(_encrypted_wire_event("$walk_older_q", sender=_AGENT_ID, ts=now_ms - 30))

    decrypt_mock = _install_fake_megolm_decrypt(
        ctx.client,
        {
            "$notice_q": title_content,
            "$notice_answered": title_content,
            "$notice_unreadable": title_content,
            "$walk_q": {"msgtype": "m.text", "body": "Thinking..."},
            "$walk_q_edit": {
                "msgtype": "m.text",
                "body": "* Pick one",
                "m.new_content": {"msgtype": "m.text", "body": "Pick one", **prompt},
            },
            "$walk_older_q": {"msgtype": "m.text", "body": "Pick one", **prompt},
        },
    )

    notice_capped = _encrypted_wire_event("$notice_q", sender=_AGENT_ID, ts=now_ms)
    second_page_fetched = False
    relations_by_thread: dict[str, list[nio.Event]] = {
        "$t_q": [nio.Event.parse_event(notice_q), walk_q],
        "$t_answered": [nio.Event.parse_event(notice_answered), walk_human, walk_older_q],
        "$t_unreadable": [nio.Event.parse_event(notice_unreadable), walk_unreadable, walk_older_q],
        "$t_capped": [nio.Event.parse_event(notice_capped)] * 5,
    }

    def _relations(_room_id: str, event_id: str, *_args: object, **_kwargs: object) -> object:
        async def _gen() -> object:
            nonlocal second_page_fetched
            for item in relations_by_thread[event_id]:
                yield item
            if event_id == "$t_capped":
                second_page_fetched = True
                yield walk_older_q

        return _gen()

    ctx.client.room_get_event_relations = MagicMock(side_effect=_relations)
    roots = [
        _encrypted_root("$t_q", latest_event=notice_q),
        _encrypted_root("$t_answered", latest_event=notice_answered),
        _encrypted_root("$t_unreadable", latest_event=notice_unreadable),
        _encrypted_root("$t_capped", latest_event=notice_capped),
    ]

    with (
        tool_runtime_context(ctx),
        patch(_MOCK_TARGET, return_value=(roots, None, False)),
        patch(_APPROVAL_STORE, return_value=None),
    ):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="all"))

    assert [(row["thread_id"], row["why"]) for row in payload["threads"]] == [
        ("$t_q", "question"),
        ("$t_answered", "your_turn"),
        ("$t_unreadable", "your_turn"),
        ("$t_capped", "your_turn"),
    ]
    assert not second_page_fetched
    decrypted_ids = [call.args[0].event_id for call in decrypt_mock.call_args_list]
    assert "$walk_human" not in decrypted_ids
    assert "$walk_older_q" not in decrypted_ids


@pytest.mark.asyncio
async def test_threads_plaintext_room_without_latest_reply_skips_latest_event_fallback() -> None:
    """A plaintext room without io.mindroom.latest_reply keeps main's behavior: no question and no /relations call."""
    ctx = _workflow_context([])
    persist_schedule_writer(ctx.runtime_paths, _AGENT_ID, entity_name="general")
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    plain_question = {
        "type": "m.room.message",
        "event_id": "$q1",
        "sender": _AGENT_ID,
        "origin_server_ts": now_ms,
        "content": {"msgtype": "m.text", "body": "Pick one", **_question_prompt()},
    }
    plain_title = {
        "type": "m.room.message",
        "event_id": "$n1",
        "sender": _AGENT_ID,
        "origin_server_ts": now_ms,
        "content": {
            "msgtype": "m.notice",
            "body": "Title",
            "io.mindroom.thread_summary": {"version": 1, "summary": "Title"},
        },
    }
    q_root = _thread_event("$plain_q", sender="@user:localhost")
    q_root.source["unsigned"] = {"m.relations": {"m.thread": {"count": 1, "latest_event": plain_question}}}
    t_root = _thread_event("$plain_title", sender="@user:localhost")
    t_root.source["unsigned"] = {"m.relations": {"m.thread": {"count": 1, "latest_event": plain_title}}}

    with (
        tool_runtime_context(ctx),
        patch(_MOCK_TARGET, return_value=([q_root, t_root], None, False)),
        patch(_APPROVAL_STORE, return_value=None),
    ):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads", workflow="all"))

    assert [(row["thread_id"], row["why"]) for row in payload["threads"]] == [
        ("$plain_q", "your_turn"),
        ("$plain_title", "your_turn"),
    ]
    ctx.client.room_get_event_relations.assert_not_called()


@pytest.mark.asyncio
async def test_visible_event_read_folds_an_encrypted_bundled_replacement() -> None:
    """A raw point read keeps the replacement bundle even though Megolm decryption strips unsigned."""
    client = make_matrix_client_mock()
    client.access_token = "test-token"  # noqa: S105
    room_id, sender = "!room:localhost", "@alice:localhost"
    edit = _encrypted_wire_event(
        "$edit",
        sender=sender,
        ts=2_000,
        relates_to={"rel_type": "m.replace", "event_id": "$original"},
    )
    original = _encrypted_wire_event(
        "$original",
        sender=sender,
        ts=1_000,
        unsigned={"m.relations": {"m.replace": edit}},
    )
    new_content = {"msgtype": "m.text", "body": "Ask Research", "m.mentions": {"user_ids": ["@research:localhost"]}}
    decrypt = _install_fake_megolm_decrypt(
        client,
        {
            "$original": {"msgtype": "m.text", "body": "Ask @dev"},
            "$edit": {"msgtype": "m.text", "body": "* Ask Research", "m.new_content": new_content},
        },
    )

    async def send(response_class: type, method: str, path: str, response_data: tuple[str]) -> object:
        assert method == "GET"
        assert "/event/" in path
        assert response_class is RawRoomEventResponse
        return RawRoomEventResponse.from_dict(original, *response_data)

    client._send.side_effect = send
    sources = await latest_visible_sources(client, room_id, ("$original",), ())

    message = sources["$original"]
    assert message.content == new_content
    assert (message.body, message.latest_event_id, message.edited_timestamp) == ("Ask Research", "$edit", 2_000)
    assert [call.args[0].event_id for call in decrypt.call_args_list] == ["$original", "$edit"]


@pytest.mark.asyncio
async def test_threads_encrypted_root_body_preview_decrypts_and_falls_back() -> None:
    """Encrypted thread roots decrypt their preview (including bundled edits) and fall back to [encrypted] on missing keys."""
    ctx = _make_context()
    root_edit = _encrypted_wire_event(
        "$root_edit",
        sender="@user:localhost",
        ts=2000,
        relates_to={"rel_type": "m.replace", "event_id": "$root_edited"},
    )
    unreadable_edit = _encrypted_wire_event(
        "$root_bad_edit",
        sender="@user:localhost",
        ts=2000,
        relates_to={"rel_type": "m.replace", "event_id": "$root_edited_missing"},
    )
    _install_fake_megolm_decrypt(
        ctx.client,
        {
            "$root_plain": {"msgtype": "m.text", "body": "Decrypted thread root"},
            "$root_edited": {"msgtype": "m.text", "body": "Original draft"},
            "$root_edit": {
                "msgtype": "m.text",
                "body": "* Edited encrypted root",
                "m.new_content": {"msgtype": "m.text", "body": "Edited encrypted root"},
            },
            "$root_edited_missing": {"msgtype": "m.text", "body": "Stale draft"},
        },
    )
    roots = [
        _encrypted_root("$root_plain"),
        _encrypted_root("$root_edited", bundled_edit=root_edit),
        _encrypted_root("$root_edited_missing", bundled_edit=unreadable_edit),
        _encrypted_root("$root_missing"),
    ]

    with tool_runtime_context(ctx), patch(_MOCK_TARGET, return_value=(roots, None, False)):
        payload = json.loads(await MatrixRoomTools().matrix_room(action="threads"))

    assert [(row["thread_id"], row["body_preview"]) for row in payload["threads"]] == [
        ("$root_plain", "Decrypted thread root"),
        ("$root_edited", "Edited encrypted root"),
        ("$root_edited_missing", "[encrypted]"),
        ("$root_missing", "[encrypted]"),
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_membership")
async def test_threads_encrypted_root_body_preview_cross_room_stays_redacted() -> None:
    """Cross-room listings keep [encrypted] root previews while still computing workflow labels."""
    ctx = _all_rooms_context()
    persist_schedule_writer(ctx.runtime_paths, _AGENT_ID, entity_name="general")
    ctx.client.room_get_state = AsyncMock(
        side_effect=lambda room_id: _shared_room_state(events=[_ENCRYPTION_STATE], room_id=room_id),
    )
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    shared_question = _encrypted_wire_event("$shared_q", sender=_AGENT_ID, ts=now_ms)
    decrypt_mock = _install_fake_megolm_decrypt(
        ctx.client,
        {
            "$here_root": {"msgtype": "m.text", "body": "Calling room secret"},
            "$shared_root": {"msgtype": "m.text", "body": "Other room secret"},
            "$shared_q": {"msgtype": "m.text", "body": "Pick one", **_question_prompt()},
        },
        expected_room_ids={"!room:localhost", "!shared:localhost"},
    )
    pages = _pages(
        {
            "!room:localhost": ([_encrypted_root("$here_root", sender="@user:localhost", ts=now_ms - 2000)], None),
            "!shared:localhost": (
                [
                    _encrypted_root(
                        "$shared_root",
                        sender="@user:localhost",
                        ts=now_ms - 1000,
                        latest_event=shared_question,
                    ),
                ],
                None,
            ),
        },
    )

    with tool_runtime_context(ctx), _mock_room_pages(pages), patch(_APPROVAL_STORE, return_value=None):
        all_payload = json.loads(
            await MatrixRoomTools().matrix_room(action="threads", room_id="all", workflow="all"),
        )
        other_payload = json.loads(
            await MatrixRoomTools().matrix_room(action="threads", room_id="!shared:localhost", workflow="all"),
        )

    assert [
        (row["room_id"], row["thread_id"], row["body_preview"], row["workflow"], row["why"])
        for row in all_payload["threads"]
    ] == [
        ("!shared:localhost", "$shared_root", "[encrypted]", "needs_you", "question"),
        ("!room:localhost", "$here_root", "Calling room secret", "needs_you", "your_turn"),
    ]
    assert [
        (row["thread_id"], row["body_preview"], row["workflow"], row["why"]) for row in other_payload["threads"]
    ] == [("$shared_root", "[encrypted]", "needs_you", "question")]
    assert "$shared_root" not in [call.args[0].event_id for call in decrypt_mock.call_args_list]
