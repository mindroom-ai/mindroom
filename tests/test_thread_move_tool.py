"""Tests for moving a thread into another room."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import nio
import pytest
from aiohttp import ClientConnectionError

import mindroom.tools  # noqa: F401
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import (
    COPIED_MENTIONS_KEY,
    EXACT_MENTIONS_KEY,
    FORK_CONTENT_KEY,
    HOOK_SOURCE_KEY,
    ORIGINAL_SENDER_KEY,
    ROUTER_AGENT_NAME,
    SKIP_MENTIONS_KEY,
    SOURCE_KIND_KEY,
    TURN_RESTRICTIONS_KEY,
    WAKE_MENTIONED_KEY,
)
from mindroom.custom_tools.thread_move import ThreadMoveTools, _plan_thread_copy
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.event_journal.models import EventClass
from mindroom.matrix.client_delivery import (
    DeliveredMatrixEvent,
    MatrixDeliveryFailure,
    MatrixDeliveryFailureKind,
    send_message_result,
)
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.matrix.event_types import STABLE_POLL_START_TYPE, UNSTABLE_POLL_START_TYPE
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.mentions import format_message_with_mentions
from mindroom.matrix.polls import PollAnswer, PollStart, build_poll_start_content
from mindroom.matrix.provenance import stamped
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.matrix.state import MatrixState
from mindroom.matrix.thread_history_result import thread_history_result
from mindroom.matrix_content_keys import (
    MEMBER_NOTIFICATION_CONTENT_KEY,
    SENDER_AUTHORED_HANDOFF_KEY,
    STREAM_STATUS_APPROVAL_PENDING,
    STREAM_STATUS_COMPLETED,
    STREAM_STATUS_KEY,
    STREAM_STATUS_PENDING,
    STREAM_STATUS_STREAMING,
    TOOL_TRACE_CONTENT_KEY,
    UNREADABLE_EDIT_NOTICE,
)
from mindroom.message_target import MessageTarget
from mindroom.reactive_triggers.matching import is_reactive_trigger_event_content
from mindroom.thread_tags import (
    RESOLVED_THREAD_TAG,
    SNOOZED_THREAD_TAG,
    THREAD_TAGS_EVENT_TYPE,
    ThreadTagRecord,
    ThreadTagsError,
    ThreadTagsState,
)
from mindroom.thread_utils import history_mentioned_user_ids
from mindroom.tool_system.events import (
    ToolTraceEntry,
    body_without_tool_markers,
    build_tool_trace_content,
    tool_markers_in_text,
    tool_markers_out_of_text,
)
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.identity_helpers import entity_ids
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.tool_position_helpers import _marked

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.tool_system.runtime_context import ToolRuntimeContext

HUMAN_ID = "@dominic:example.org"
CODE_ID = "@mindroom_code:example.org"
ABSENT_ID = "@mindroom_research:example.org"
ENTITY_IDS = {CODE_ID: "code", ABSENT_ID: "research", "@mindroom_router:example.org": ROUTER_AGENT_NAME}
TEXT_KEYS = {"msgtype", "body", "format", "formatted_body", TOOL_TRACE_CONTENT_KEY}


def _message(sender: str, content: dict[str, Any], event_id: str = "$event:example.org") -> ResolvedVisibleMessage:
    return ResolvedVisibleMessage.synthetic(
        sender=sender,
        body=str(content.get("body", "")),
        event_id=event_id,
        content=content,
    )


def _plan(
    *messages: ResolvedVisibleMessage,
    display_names: dict[str, str] | None = None,
    mentioned_user_ids: list[str] | None = None,
    mover_id: str = CODE_ID,
) -> list[dict[str, Any]]:
    plan = _plan_thread_copy(
        messages,
        entity_name_for_sender=ENTITY_IDS.get,
        is_historical_sender=lambda _sender: False,
        is_human_requester=lambda requester: requester not in ENTITY_IDS,
        mover_id=mover_id,
        display_names=display_names if display_names is not None else {HUMAN_ID: "Dominic"},
        mentioned_user_ids=lambda _content: list(mentioned_user_ids or []),
        turn_restrictions=TurnRestrictions(),
    )
    return [stamped(content, provenance) for content, provenance in plan]


def test_plan_posts_the_movers_messages_as_they_appeared() -> None:
    """The moving agent re-posts its own message unchanged."""
    [copy] = _plan(_message(CODE_ID, {"msgtype": "m.text", "body": "done"}, "$reply:example.org"))

    assert copy["body"] == "done"
    assert ORIGINAL_SENDER_KEY not in copy


@pytest.mark.parametrize(
    "body",
    ["🎤 fix the parser", "@code could you help with this?", "Dominic: hi from an earlier move"],
)
def test_plan_reposts_the_movers_own_relays_as_they_appeared(body: str) -> None:
    """Voice transcripts, handoffs, and earlier move copies keep who they speak for, without a second name."""
    [copy] = _plan(_message(CODE_ID, {"msgtype": "m.text", "body": body, ORIGINAL_SENDER_KEY: HUMAN_ID}))

    assert copy[ORIGINAL_SENDER_KEY] == HUMAN_ID
    assert copy["body"] == body


def test_plan_reposts_another_movers_copy_without_a_second_name() -> None:
    """A copy an earlier move posted through another account already names its author."""
    earlier = {"msgtype": "m.text", "body": "Dominic: hi", ORIGINAL_SENDER_KEY: HUMAN_ID, SKIP_MENTIONS_KEY: True}
    [copy] = _plan(_message(ABSENT_ID, earlier), display_names={ABSENT_ID: "Research"})

    assert copy[ORIGINAL_SENDER_KEY] == HUMAN_ID
    assert copy["body"] == "Dominic: hi"


def test_plan_names_the_poster_of_a_relayed_delegation() -> None:
    """An absent agent's post on someone's behalf is shown as the agent's words and still speaks for that person."""
    [copy] = _plan(
        _message(
            ABSENT_ID,
            {"msgtype": "m.text", "body": "@code please check the logs", ORIGINAL_SENDER_KEY: HUMAN_ID},
        ),
        display_names={HUMAN_ID: "Dominic", ABSENT_ID: "Research"},
    )

    assert copy[ORIGINAL_SENDER_KEY] == HUMAN_ID
    assert copy["body"] == "Research: @code please check the logs"


def test_plan_ignores_relay_attribution_claimed_by_a_human() -> None:
    """Only managed senders can attribute a message to someone else."""
    [copy] = _plan(_message(HUMAN_ID, {"msgtype": "m.text", "body": "hi", ORIGINAL_SENDER_KEY: CODE_ID}))

    assert copy[ORIGINAL_SENDER_KEY] == HUMAN_ID
    assert copy["body"] == "Dominic: hi"


@pytest.mark.parametrize("author", [CODE_ID, ABSENT_ID, HUMAN_ID])
def test_moved_handoff_passively_keeps_its_author_across_moves(author: str) -> None:
    """Do not transfer a handoff's requester or dispatch/fork metadata when copying history."""
    content = {
        "msgtype": "m.text",
        "body": "Check the logs",
        ORIGINAL_SENDER_KEY: "@requester:example.org",
        SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        SENDER_AUTHORED_HANDOFF_KEY: True,
        FORK_CONTENT_KEY: {"thread_id": "$parent:example.org"},
    }
    names = {ABSENT_ID: "Research", HUMAN_ID: "Dominic"}
    [copy] = _plan(_message(author, content), display_names=names)
    assert copy.get(ORIGINAL_SENDER_KEY) == (None if author == CODE_ID else author)
    assert copy["body"] == (content["body"] if author == CODE_ID else f"{names[author]}: {content['body']}")
    assert copy[SKIP_MENTIONS_KEY] is True
    assert copy["m.mentions"] == {}
    assert not copy.keys() & {SOURCE_KIND_KEY, SENDER_AUTHORED_HANDOFF_KEY, FORK_CONTENT_KEY}
    [copied_again] = _plan(_message(CODE_ID, copy), mover_id=ABSENT_ID, display_names={CODE_ID: "Code"})
    assert copied_again[ORIGINAL_SENDER_KEY] == author
    assert copied_again["body"] == (f"Code: {copy['body']}" if author == CODE_ID else copy["body"])
    assert not copied_again.keys() & {SOURCE_KIND_KEY, SENDER_AUTHORED_HANDOFF_KEY, FORK_CONTENT_KEY}


def test_plan_attributes_human_and_other_entity_messages_to_their_authors() -> None:
    """Messages of people and of entities other than the mover name their author."""
    human, absent = _plan(
        _message(HUMAN_ID, {"msgtype": "m.text", "body": "hi"}),
        _message(ABSENT_ID, {"msgtype": "m.text", "body": "found it"}),
    )

    assert human[ORIGINAL_SENDER_KEY] == HUMAN_ID
    assert absent[ORIGINAL_SENDER_KEY] == ABSENT_ID


@pytest.mark.parametrize(
    "content",
    [
        {"msgtype": "m.notice", "body": "Thread summary"},
        {"msgtype": "m.text", "body": "...", STREAM_STATUS_KEY: STREAM_STATUS_PENDING},
        {"msgtype": "m.text", "body": "partial", STREAM_STATUS_KEY: STREAM_STATUS_STREAMING},
        {"msgtype": "m.text", "body": "waiting", STREAM_STATUS_KEY: STREAM_STATUS_APPROVAL_PENDING},
    ],
)
def test_plan_skips_notices_and_in_progress_replies(content: dict[str, Any]) -> None:
    """Runtime notices and replies still being written are not copied."""
    assert _plan(_message(CODE_ID, content)) == []


def test_plan_keeps_completed_replies() -> None:
    """A finished streamed reply is copied."""
    [copy] = _plan(
        _message(CODE_ID, {"msgtype": "m.text", "body": "all done", STREAM_STATUS_KEY: STREAM_STATUS_COMPLETED}),
    )

    assert copy["body"] == "all done"


def test_plan_copies_only_allowlisted_keys() -> None:
    """Run, stream, relation, and attachment metadata never carry over, and every copy is mention-guarded."""
    content = {
        "msgtype": "m.text",
        "body": "@code please check",
        "format": "org.matrix.custom.html",
        "formatted_body": "<p>please check</p>",
        TOOL_TRACE_CONTENT_KEY: {"version": 2, "events": []},
        "m.relates_to": {"rel_type": "m.thread", "event_id": "$root:example.org"},
        "m.mentions": {"user_ids": [CODE_ID]},
        "io.mindroom.ai_run": {"run_id": "run"},
        STREAM_STATUS_KEY: STREAM_STATUS_COMPLETED,
        "com.mindroom.attachment_ids": ["att_1"],
        "io.mindroom.interactive": {"options": []},
    }
    own, relayed = _plan(_message(CODE_ID, content), _message(HUMAN_ID, content), mentioned_user_ids=[CODE_ID])

    for copy in (own, relayed):
        assert copy[SKIP_MENTIONS_KEY] is True
        assert copy["m.mentions"] == {}
        assert copy[COPIED_MENTIONS_KEY] == [CODE_ID]
    assert set(own) == {*TEXT_KEYS, SKIP_MENTIONS_KEY, "m.mentions", COPIED_MENTIONS_KEY}
    assert set(relayed) == {
        *TEXT_KEYS,
        SKIP_MENTIONS_KEY,
        "m.mentions",
        COPIED_MENTIONS_KEY,
        ORIGINAL_SENDER_KEY,
    }


@pytest.mark.parametrize("marker", [True, False, 1, "true"], ids=["true", "false", "integer", "string"])
def test_plan_copies_member_notifications_as_context_without_mentions(marker: object) -> None:
    """Only literal notification markers survive the move and opt out of dispatch and room watches."""
    message = _message(
        HUMAN_ID,
        {
            "msgtype": "m.text",
            "body": "Build finished @code",
            "m.mentions": {"user_ids": [HUMAN_ID]},
            MEMBER_NOTIFICATION_CONTENT_KEY: marker,
        },
    )
    [copied] = _plan(message, mentioned_user_ids=[CODE_ID])

    assert copied["m.mentions"] == {}
    assert copied[SKIP_MENTIONS_KEY] is True
    if marker is True:
        assert copied[MEMBER_NOTIFICATION_CONTENT_KEY] is True
        assert COPIED_MENTIONS_KEY not in copied
    else:
        assert MEMBER_NOTIFICATION_CONTENT_KEY not in copied
        assert copied[COPIED_MENTIONS_KEY] == [CODE_ID]

    views = ingestion_timeline_views(
        room_id=TARGET_ROOM_ID,
        source={
            "type": "m.room.message",
            "event_id": "$copy:example.org",
            "sender": CODE_ID,
            "origin_server_ts": 1000,
            "content": copied,
        },
        provenance=nio.TimelineEventProvenance.LIVE,
        sender_is_managed=lambda sender: sender == CODE_ID,
    )
    assert views is not None
    assert views[0].event_class is (EventClass.CONTEXT_ONLY if marker is True else EventClass.ACTIONABLE)
    assert is_reactive_trigger_event_content(copied) is (marker is True)


@pytest.mark.parametrize(
    "content",
    [
        {"msgtype": "m.location", "body": "Office", "geo_uri": "geo:52.37,4.89"},
        {
            "msgtype": "m.audio",
            "body": "voice.ogg",
            "url": "mxc://example.org/voice",
            "org.matrix.msc3245.voice": {},
            "org.matrix.msc1767.audio": {"duration": 2000, "waveform": [0, 512, 1024]},
        },
    ],
)
def test_plan_keeps_fields_clients_need_to_render_the_copy(content: dict[str, Any]) -> None:
    """Locations keep their map and voice notes still play as voice notes."""
    [copy] = _plan(_message(CODE_ID, content))

    assert {key: copy[key] for key in content} == content


def test_plan_prefixes_relayed_text() -> None:
    """Relayed text shows its author because clients do not render the relay sender."""
    [copy] = _plan(
        _message(
            HUMAN_ID,
            {"msgtype": "m.text", "body": "hi", "format": "org.matrix.custom.html", "formatted_body": "<p>hi</p>"},
        ),
    )

    assert copy["body"] == "Dominic: hi"
    assert copy["formatted_body"] == "<strong>Dominic</strong>: <p>hi</p>"


def test_plan_prefix_keeps_a_leading_tool_marker_on_its_own_line() -> None:
    """A relayed reply that opens with a tool call keeps that marker recognizable."""
    trace = build_tool_trace_content([ToolTraceEntry(type="tool_call_completed", tool_name="shell")]) or {}
    [copy] = _plan(_message(ABSENT_ID, {"msgtype": "m.text", "body": "🔧 `shell` [1]\n\nfound it", **trace}))

    assert copy["body"].splitlines()[0].endswith(":")
    assert body_without_tool_markers(copy["body"], copy).splitlines()[-1] == "found it"
    assert "🔧" not in body_without_tool_markers(copy["body"], copy)


@pytest.mark.parametrize("events", [5, "events", [1, None, {"tool_name": 3, "at": "x"}]])
def test_plan_relays_a_malformed_trace_without_failing(events: object) -> None:
    """Any room member can write the trace, so a copy reads one of any shape as its text alone."""
    content = {"msgtype": "m.text", "body": "Done.", "formatted_body": "<p>Done.</p>"}
    content[TOOL_TRACE_CONTENT_KEY] = {"version": 3, "events": events}
    [copy] = _plan(_message(ABSENT_ID, content), display_names={ABSENT_ID: "Research"})

    assert copy["body"] == "Research: Done."
    assert tool_markers_out_of_text(copy) is copy


def test_plan_escapes_display_name_in_formatted_prefix() -> None:
    """A display name cannot inject markup into the relayed copy."""
    [copy] = _plan(
        _message(
            HUMAN_ID,
            {"msgtype": "m.text", "body": "hi", "format": "org.matrix.custom.html", "formatted_body": "hi"},
        ),
        display_names={HUMAN_ID: "<b>Dom</b>"},
    )

    assert copy["formatted_body"] == "<strong>&lt;b&gt;Dom&lt;/b&gt;</strong>: hi"


def test_plan_prefixes_relayed_media_caption() -> None:
    """Relayed media keeps its file and shows the author in the caption."""
    plain, captioned = _plan(
        _message(HUMAN_ID, {"msgtype": "m.image", "body": "photo.png", "url": "mxc://example.org/abc"}),
        _message(
            HUMAN_ID,
            {"msgtype": "m.image", "body": "look", "filename": "photo.png", "url": "mxc://example.org/abc"},
        ),
    )

    assert plain["filename"] == "photo.png"
    assert plain["body"] == "Dominic: photo.png"
    assert plain["url"] == "mxc://example.org/abc"
    assert captioned["filename"] == "photo.png"
    assert captioned["body"] == "Dominic: look"


@pytest.mark.parametrize("msgtype", [[], {}], ids=["list", "dict"])
def test_plan_relays_a_msgtype_that_is_not_text_as_plain_content(msgtype: object) -> None:
    """An edit can install any msgtype its sender writes, so one that is not text is not media."""
    [copy] = _plan(_message(HUMAN_ID, {"msgtype": msgtype, "body": "photo.png"}))

    assert copy["body"] == "Dominic: photo.png"
    assert "filename" not in copy


def test_plan_name_falls_back_to_user_id() -> None:
    """A sender without a display name is named by Matrix user ID."""
    [copy] = _plan(_message(HUMAN_ID, {"msgtype": "m.text", "body": "hi"}), display_names={})

    assert copy["body"] == f"{HUMAN_ID}: hi"


SOURCE_ROOM_ID = "!source:localhost"
TARGET_ROOM_ID = "!target:localhost"
ROOT_ID = "$root:localhost"
REQUESTER_ID = "@user:localhost"
MODULE = "mindroom.custom_tools.thread_move"


@dataclass
class _Move:
    context: ToolRuntimeContext
    ids: dict[str, str]
    source_state: nio.RoomGetStateResponse


@dataclass
class _MatrixMocks:
    send: AsyncMock
    set_tag: AsyncMock
    members: AsyncMock


def _move(
    tmp_path: Path,
    *,
    thread_id: str | None = ROOT_ID,
) -> _Move:
    config = bind_runtime_paths(
        Config(agents={name: AgentConfig(display_name=name.title()) for name in ("general", "code", "research")}),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    ids = {name: matrix_id.full_id for name, matrix_id in entity_ids(config, runtime_paths).items()}
    client = make_matrix_client_mock(user_id=ids["general"])
    source_state = nio.RoomGetStateResponse(
        [{"type": "m.room.create", "state_key": "", "content": {}}],
        SOURCE_ROOM_ID,
    )
    client.room_get_state.return_value = source_state
    room = nio.MatrixRoom(SOURCE_ROOM_ID, ids["general"])
    room.add_member(REQUESTER_ID, "Dominic", None)
    context = make_test_tool_runtime_context(
        agent_name="general",
        target=MessageTarget.resolve(room_id=SOURCE_ROOM_ID, thread_id=thread_id, reply_to_event_id=None),
        requester_id=REQUESTER_ID,
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        room=room,
    )
    return _Move(context=context, ids=ids, source_state=source_state)


def _thread(move: _Move) -> list[ResolvedVisibleMessage]:
    return [
        _message(REQUESTER_ID, {"msgtype": "m.text", "body": "can you two look at this"}, ROOT_ID),
        _message(move.ids["code"], {"msgtype": "m.text", "body": "@research found it?"}, "$code:localhost"),
        _message(move.ids["research"], {"msgtype": "m.text", "body": "yes"}, "$research:localhost"),
        _message(move.ids["general"], {"msgtype": "m.notice", "body": "Thread summary"}, "$summary:localhost"),
        _message(
            move.ids["general"],
            {"msgtype": "m.text", "body": "Moving...", STREAM_STATUS_KEY: STREAM_STATUS_STREAMING},
            "$current:localhost",
        ),
    ]


def _delivered_sends() -> AsyncMock:
    event_ids = iter(f"$copy{index}:localhost" for index in range(100))

    async def send(_client: object, _room_id: str, content: dict[str, Any], **_kwargs: object) -> DeliveredMatrixEvent:
        return DeliveredMatrixEvent(event_id=next(event_ids), content_sent=content)

    return AsyncMock(side_effect=send)


@contextmanager
def _matrix(
    move: _Move,
    history: list[ResolvedVisibleMessage],
    *,
    members: set[str] | None = None,
    encryption: tuple[bool | MatrixDeliveryFailure, bool | MatrixDeliveryFailure] = (False, False),
    send: AsyncMock | None = None,
    set_tag: AsyncMock | None = None,
    full_history: bool = True,
) -> Iterator[_MatrixMocks]:
    if members is None:
        members = {REQUESTER_ID, move.ids["general"], move.ids["code"]}
    mocks = _MatrixMocks(
        send or _delivered_sends(),
        set_tag or AsyncMock(return_value=None),
        AsyncMock(return_value=members),
    )

    async def room_encryption(_client: object, room_id: str, **_kwargs: object) -> bool | MatrixDeliveryFailure:
        return encryption[0] if room_id == SOURCE_ROOM_ID else encryption[1]

    with (
        patch(
            f"{MODULE}.complete_thread_history",
            new=AsyncMock(return_value=thread_history_result(history, is_full_history=full_history)),
        ),
        patch(f"{MODULE}.get_room_members", new=mocks.members),
        patch(f"{MODULE}.resolve_room_encryption_outcome", new=AsyncMock(side_effect=room_encryption)),
        patch(f"{MODULE}.send_message_result", new=mocks.send),
        patch(f"{MODULE}.set_thread_tag", new=mocks.set_tag),
        tool_runtime_context(move.context),
    ):
        yield mocks


async def _run(room_id: str = TARGET_ROOM_ID, thread_id: str | None = None) -> dict[str, Any]:
    return json.loads(await ThreadMoveTools().move_thread(room_id, thread_id))


def test_thread_move_tool_registered(tmp_path: Path) -> None:
    """The tool is one room-context capability with a single function."""
    move = _move(tmp_path)
    metadata = builtin_tool_registry().entries["thread_move"]

    assert metadata.function_names == ("move_thread",)
    assert metadata.requires_room_context is True
    assert isinstance(
        get_tool_by_name("thread_move", move.context.runtime_paths, worker_target=None, tools=builtin_tool_registry()),
        ThreadMoveTools,
    )


@pytest.mark.asyncio
async def test_move_thread_without_context_returns_error() -> None:
    """The tool refuses to run outside a tool runtime context."""
    payload = await _run()

    assert payload["status"] == "error"
    assert payload["message"] == "Thread move tool context is unavailable in this runtime path."


@pytest.mark.asyncio
async def test_move_thread_requires_a_thread(tmp_path: Path) -> None:
    """A room-level conversation has no thread to move."""
    move = _move(tmp_path, thread_id=None)
    with _matrix(move, _thread(move)) as mocks:
        payload = await _run()

    assert payload["status"] == "error"
    assert "thread_id is required" in payload["message"]
    mocks.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_move_thread_rejects_current_room(tmp_path: Path) -> None:
    """Moving a thread into its own room would only duplicate it."""
    move = _move(tmp_path)
    with _matrix(move, _thread(move)) as mocks:
        payload = await _run(SOURCE_ROOM_ID)

    assert payload == {
        "message": "The thread is already in this room.",
        "status": "error",
        "tool": "thread_move",
    }
    mocks.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_move_thread_resolves_an_alias_of_an_unconfigured_room(tmp_path: Path) -> None:
    """A room MindRoom did not create is found through its Matrix alias."""
    move = _move(tmp_path)
    move.context.client.room_resolve_alias = AsyncMock(
        return_value=nio.RoomResolveAliasResponse("#ideas:localhost", TARGET_ROOM_ID, ["localhost"]),
    )
    with _matrix(move, _thread(move)) as mocks:
        payload = await _run("#ideas:localhost")

    move.context.client.room_resolve_alias.assert_awaited_once_with("#ideas:localhost")
    assert payload["status"] == "ok"
    assert {call.args[1] for call in mocks.send.await_args_list[:3]} == {TARGET_ROOM_ID}


@pytest.mark.parametrize("room_id", ["#missing:localhost", "ideas"])
@pytest.mark.asyncio
async def test_move_thread_rejects_an_unknown_room(tmp_path: Path, room_id: str) -> None:
    """A room name that resolves to no room is reported as unknown, not as an access problem."""
    move = _move(tmp_path)
    move.context.client.room_resolve_alias = AsyncMock(
        return_value=nio.RoomResolveAliasError("Room alias not found", "M_NOT_FOUND"),
    )
    with _matrix(move, _thread(move)) as mocks:
        payload = await _run(room_id)

    assert payload["message"] == f"Unknown room {room_id!r}; pass a room ID, alias, or configured room name."
    mocks.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_move_thread_rejects_unauthorized_target(tmp_path: Path) -> None:
    """A requester who may not act in the target room cannot move a thread there."""
    move = _move(tmp_path)
    with (
        _matrix(move, _thread(move)) as mocks,
        patch(f"{MODULE}.room_access_allowed", new=AsyncMock(return_value=False)),
    ):
        payload = await _run()

    assert payload["status"] == "error"
    assert payload["message"] == "Not authorized to access the target room."
    mocks.send.assert_not_awaited()


@pytest.mark.parametrize("unreadable", [False, True])
@pytest.mark.asyncio
async def test_move_thread_requires_the_moving_agent_in_target(tmp_path: Path, *, unreadable: bool) -> None:
    """The moving agent posts the copies, so it must be in the target room."""
    move = _move(tmp_path)
    members = {REQUESTER_ID, *move.ids.values()} - {move.ids["general"]}
    with (
        _matrix(move, _thread(move), members=members) as mocks,
        # That cause is reported before the requester's access is checked.
        patch(f"{MODULE}.room_access_allowed", new=AsyncMock(return_value=False)) as access,
    ):
        if unreadable:
            # An account outside the room cannot read its members.
            mocks.members.return_value = None
        payload = await _run()

    assert payload["status"] == "error"
    assert payload["message"] == "Invite general to the target room before moving a thread there."
    mocks.send.assert_not_awaited()
    access.assert_not_awaited()


@pytest.mark.asyncio
async def test_move_thread_rejects_incomplete_history(tmp_path: Path) -> None:
    """A thread whose full history cannot be read is refused instead of moved in part."""
    move = _move(tmp_path)
    with _matrix(move, _thread(move), full_history=False) as mocks:
        payload = await _run()

    assert payload["message"] == "This thread could not be read in full, so it cannot be moved."
    mocks.send.assert_not_awaited()


def _set_joined_history_visibility(move: _Move) -> None:
    """Give the mover and requester different cutoffs for source history."""
    move.source_state.events.extend(
        [
            {
                "type": "m.room.history_visibility",
                "state_key": "",
                "origin_server_ts": 1,
                "content": {"history_visibility": "joined"},
            },
            *(
                {
                    "type": "m.room.member",
                    "state_key": user_id,
                    "sender": user_id,
                    "origin_server_ts": timestamp,
                    "content": {"membership": "join"},
                }
                for user_id, timestamp in ((move.ids["general"], 10), (REQUESTER_ID, 30))
            ),
        ],
    )


@pytest.mark.parametrize("explicit", [False, True], ids=["active-thread", "explicit-pre-join-reply"])
@pytest.mark.asyncio
async def test_move_thread_refuses_history_the_requester_cannot_read(tmp_path: Path, *, explicit: bool) -> None:
    """The bot joined before the thread started; the requester can only see its later replies."""
    move = _move(tmp_path)
    client = move.context.client
    _set_joined_history_visibility(move)
    history = [replace(message, timestamp=ts) for message, ts in zip(_thread(move), (20, 25, 40, 41, 42), strict=True)]
    history[0] = replace(history[0], sender=move.ids["general"])
    old_reply = history[1]
    raw_reply = nio.RoomGetEventResponse.from_dict(
        {
            "type": "m.room.message",
            "event_id": old_reply.event_id,
            "room_id": SOURCE_ROOM_ID,
            "sender": old_reply.sender,
            "origin_server_ts": old_reply.timestamp,
            "content": {**old_reply.content, "m.relates_to": {"rel_type": "m.thread", "event_id": ROOT_ID}},
        },
    )
    client.room_get_event = AsyncMock(
        side_effect=lambda _, event_id: (
            raw_reply if event_id == old_reply.event_id else nio.RoomGetEventError("Missing", status_code="M_NOT_FOUND")
        ),
    )
    put_state = client.room_put_state = AsyncMock()
    move.context = replace(move.context, relations=make_relation_lookup(client=client))
    with _matrix(move, history) as mocks:
        payload = await _run(thread_id=old_reply.event_id if explicit else None)
        if explicit:
            assert payload == await _run(thread_id="$missing:localhost")

    assert payload["status"] == "error"
    assert payload["message"] == (
        "Failed to resolve a canonical thread root for the target event."
        if explicit
        else "This thread could not be read in full, so it cannot be moved."
    )
    mocks.send.assert_not_awaited()
    mocks.set_tag.assert_not_awaited()
    put_state.assert_not_awaited()


@pytest.mark.parametrize(
    ("root_ts", "redacted", "allowed"),
    [
        pytest.param(35, True, True, id="post-join-redaction"),
        pytest.param(20, True, False, id="pre-join-redaction"),
        pytest.param(35, False, False, id="unredacted"),
        pytest.param(None, False, False, id="missing"),
    ],
)
@pytest.mark.asyncio
async def test_move_thread_verifies_the_absent_root(
    tmp_path: Path,
    root_ts: int | None,
    *,
    redacted: bool,
    allowed: bool,
) -> None:
    """An absent root permits a move only if Matrix confirms it is redacted and visible to the requester."""
    move = _move(tmp_path)
    _set_joined_history_visibility(move)
    client = move.context.client
    if root_ts is None:
        root = nio.RoomGetEventError("Missing", status_code="M_NOT_FOUND")
    else:
        root = nio.RoomGetEventResponse.from_dict(
            {
                "type": "m.room.message",
                "event_id": ROOT_ID,
                "room_id": SOURCE_ROOM_ID,
                "sender": move.ids["general"],
                "origin_server_ts": root_ts,
                "content": {} if redacted else {"msgtype": "m.text", "body": "Original root"},
                "unsigned": {"redacted_because": {"event_id": "$redaction", "sender": REQUESTER_ID, "content": {}}}
                if redacted
                else {},
            },
        )
    client.room_get_event = AsyncMock(return_value=root)
    replies = [replace(message, timestamp=ts) for message, ts in zip(_thread(move)[1:3], (40, 41), strict=True)]

    with _matrix(move, replies) as mocks:
        payload = await _run()

    if allowed:
        assert payload["status"] == "ok", payload
        assert payload["copied"] == 2
        first_copy, second_copy, notice = mocks.send.await_args_list
        assert first_copy.args[1] == second_copy.args[1] == TARGET_ROOM_ID
        assert first_copy.args[2]["body"].endswith(replies[0].body)
        assert "m.relates_to" not in first_copy.args[2]
        assert second_copy.args[2]["m.relates_to"]["event_id"] == payload["thread_id"]
        assert notice.args[1] == SOURCE_ROOM_ID
        mocks.set_tag.assert_awaited_once_with(
            client,
            SOURCE_ROOM_ID,
            ROOT_ID,
            RESOLVED_THREAD_TAG,
            set_by=REQUESTER_ID,
        )
    else:
        assert payload["status"] == "error"
        assert payload["message"] == "This thread could not be read in full, so it cannot be moved."
        mocks.send.assert_not_awaited()
        mocks.set_tag.assert_not_awaited()
    client.room_get_event.assert_awaited_once_with(SOURCE_ROOM_ID, ROOT_ID)


@pytest.mark.parametrize(
    ("encryption", "message"),
    [
        ((True, False), "Cannot move a thread from an encrypted room into an unencrypted room."),
        (
            (MatrixDeliveryFailure(MatrixDeliveryFailureKind.UNKNOWN_ENCRYPTION_STATE, "unknown"), False),
            "Could not determine whether the source and target rooms are encrypted.",
        ),
    ],
)
@pytest.mark.asyncio
async def test_move_thread_refuses_encrypted_to_unencrypted(
    tmp_path: Path,
    encryption: tuple[bool | MatrixDeliveryFailure, bool],
    message: str,
) -> None:
    """End-to-end encrypted content is never re-posted in plaintext."""
    move = _move(tmp_path)
    with _matrix(move, _thread(move), encryption=encryption) as mocks:
        payload = await _run()

    assert payload["message"] == message
    mocks.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_move_thread_rejects_thread_with_only_skipped_messages(tmp_path: Path) -> None:
    """A thread with nothing to copy is refused before anything is posted."""
    move = _move(tmp_path)
    with _matrix(move, _thread(move)[3:]) as mocks:
        payload = await _run()

    assert payload["message"] == "This thread has no messages to move."
    mocks.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_mover_reposts_other_authors_with_their_names(tmp_path: Path) -> None:
    """With no owner account anywhere, the moving agent posts every copy in order, naming each other author."""
    move = _move(tmp_path)
    thread = [*_thread(move)[:3], _message(move.ids["general"], {"msgtype": "m.text", "body": "on it"}, "$own:x")]
    with _matrix(move, thread) as mocks:
        payload = await _run()

    copies = mocks.send.await_args_list[:4]
    assert [call.args[0] for call in copies] == [move.context.client] * 4
    assert {call.args[1] for call in copies} == {TARGET_ROOM_ID}
    root, code_reply, research_reply, own = (call.args[2] for call in copies)
    assert "m.relates_to" not in root
    assert root[ORIGINAL_SENDER_KEY] == REQUESTER_ID
    assert root["body"] == "Dominic: can you two look at this"
    assert code_reply["body"] == f"{move.ids['code']}: @research found it?"
    assert code_reply[ORIGINAL_SENDER_KEY] == move.ids["code"]
    assert code_reply[SKIP_MENTIONS_KEY] is True
    assert (own["body"], ORIGINAL_SENDER_KEY in own) == ("on it", False)
    assert code_reply["m.relates_to"] == {
        "rel_type": "m.thread",
        "event_id": "$copy0:localhost",
        "is_falling_back": True,
        "m.in_reply_to": {"event_id": "$copy0:localhost"},
    }
    assert research_reply[ORIGINAL_SENDER_KEY] == move.ids["research"]
    assert research_reply["m.relates_to"]["m.in_reply_to"] == {"event_id": "$copy1:localhost"}
    assert payload["status"] == "ok"
    assert payload["room_id"] == TARGET_ROOM_ID
    assert payload["thread_id"] == "$copy0:localhost"
    assert payload["link"] == "https://matrix.to/#/%21target%3Alocalhost/%24copy0%3Alocalhost?via=localhost"
    assert payload["copied"] == 4
    assert payload["skipped"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("tagged", ["code", "research"]),
        ("exact_nobody", []),
        ("exact_code", ["code"]),
        ("wake_mentioned_false", []),
        ("skip_mentions", []),
    ],
)
async def test_moved_message_mentions_whom_its_original_did(tmp_path: Path, case: str, expected: list[str]) -> None:
    """A message moved once or twice counts as mentioning earlier exactly the agents its original did."""
    move = _move(tmp_path)
    config, runtime_paths = move.context.config, move.context.runtime_paths
    markers = {
        "tagged": {},
        "exact_nobody": {"m.mentions": {"user_ids": []}, EXACT_MENTIONS_KEY: True},
        "exact_code": {"m.mentions": {"user_ids": [move.ids["code"]]}, EXACT_MENTIONS_KEY: True},
        "wake_mentioned_false": {WAKE_MENTIONED_KEY: False},
        "skip_mentions": {SKIP_MENTIONS_KEY: True},
    }[case]
    card = format_message_with_mentions(config, runtime_paths, "Review card: @code and @research signed off")
    thread = [
        _message(REQUESTER_ID, {"msgtype": "m.text", "body": "status?"}, ROOT_ID),
        _message(move.ids[ROUTER_AGENT_NAME], {**card, **markers}, "$card:localhost"),
    ]

    names = {user_id: name for name, user_id in move.ids.items()}

    def mentioned(messages: list[ResolvedVisibleMessage]) -> list[str]:
        return [
            names[user_id]
            for message in messages
            for user_id in history_mentioned_user_ids(message.content, config, runtime_paths)
            if user_id in names
        ]

    async def moved(messages: list[ResolvedVisibleMessage]) -> list[ResolvedVisibleMessage]:
        with _matrix(move, messages) as mocks:
            payload = await _run()
        assert payload["copied"] == 2
        return [_message(move.ids["general"], call.args[2]) for call in mocks.send.await_args_list[:2]]

    assert mentioned(thread) == expected
    moved_once = await moved(thread)
    assert move.ids["code"] in moved_once[1].content["body"]
    assert mentioned(moved_once) == expected
    assert mentioned(await moved(moved_once)) == expected


@pytest.mark.asyncio
async def test_move_thread_leaves_tags_on_source_posts_notice_and_resolves_source(tmp_path: Path) -> None:
    """Even on repeat moves, source tags and their claimed authors never reach the destination."""
    move = _move(tmp_path)
    general = move.context.client
    move.source_state.events.extend(
        {
            "type": THREAD_TAGS_EVENT_TYPE,
            "state_key": json.dumps([ROOT_ID, tag]),
            "sender": HUMAN_ID,
            "origin_server_ts": 100,
            "content": {"set_by": HUMAN_ID, "set_at": "2026-10-09T12:00:00Z", **content},
        }
        for tag, content in {
            "ideas": {"note": "Source-room topic"},
            "pending-restart": {"set_by": REQUESTER_ID, "data": {"target": "source-only"}},
            SNOOZED_THREAD_TAG: {"data": {"until": "2026-10-10T12:00:00Z"}},
            RESOLVED_THREAD_TAG: {},
        }.items()
    )
    with _matrix(move, _thread(move)) as mocks:
        payloads = [await _run(), await _run()]

    resolve = call(general, SOURCE_ROOM_ID, ROOT_ID, RESOLVED_THREAD_TAG, set_by=REQUESTER_ID)
    assert mocks.set_tag.await_args_list == [resolve, resolve]
    assert move.context.resolved_thread_ids == {ROOT_ID}
    assert payloads[0]["link"] != payloads[1]["link"]
    notices = [sent.args[2] for sent in mocks.send.await_args_list if sent.args[1] == SOURCE_ROOM_ID]
    for notice, payload in zip(notices, payloads, strict=True):
        assert notice["msgtype"] == "m.notice"
        assert notice["body"] == f"Moved to {payload['link']}"
        assert notice[SKIP_MENTIONS_KEY] is True
        assert notice["m.relates_to"]["event_id"] == ROOT_ID
        assert notice["m.relates_to"]["m.in_reply_to"] == {"event_id": "$current:localhost"}
        assert payload["status"] == "ok"
        assert payload["tags_copied"] == []
        assert payload["warnings"] == []


_SHELL_CALL = {"type": "tool_call_completed", "tool_name": "shell"}


def _real_sends(move: _Move) -> tuple[AsyncMock, AsyncMock]:
    """Return what Matrix gets from the moving agent's client, and a send that goes through the real one to it."""
    event_ids = iter(f"$copy{index}:localhost" for index in range(100))
    room_send = AsyncMock(side_effect=lambda **_kwargs: nio.RoomSendResponse(next(event_ids), TARGET_ROOM_ID))
    move.context.client.room_send = room_send
    return room_send, AsyncMock(wraps=send_message_result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("index", "event_type"),
    [(0, UNSTABLE_POLL_START_TYPE), (1, STABLE_POLL_START_TYPE)],
    ids=["root", "reply"],
)
async def test_move_thread_sends_poll_definition_as_valid_text(tmp_path: Path, index: int, event_type: str) -> None:
    """Poll starts survive as non-votable text at either position, even without a fallback body."""
    move = _move(tmp_path)
    history = _thread(move)[:2]
    draft = PollStart("Lunch?", (PollAnswer("a", "Pizza"), PollAnswer("b", "Tacos")), event_type=event_type)
    content = build_poll_start_content(draft)
    if index == 1:
        content = {"m.poll": content["m.poll"]}
    else:
        content["body"] = f"{content['body']}\n\n{UNREADABLE_EDIT_NOTICE}"
    event_id = history[index].event_id
    history[index] = ResolvedVisibleMessage.from_message_data(
        {"sender": move.ids["general"], "timestamp": index, "event_id": event_id, "content": content},
        thread_id=ROOT_ID,
        latest_event_id=event_id,
        event_type=event_type,
    )
    assert 'call polls(action="get", event_id=' in history[index].body
    room_send, send = _real_sends(move)
    with _matrix(move, history, send=send) as mocks:
        payload = await _run()

    assert payload["status"] == "ok"
    assert payload["copied"] == 2
    assert payload["thread_id"] == "$copy0:localhost"
    sent = room_send.await_args_list[index].kwargs
    assert sent["message_type"] == "m.room.message"
    copied = sent["content"]
    event = nio.Event.parse_event(
        {
            "type": sent["message_type"],
            "event_id": f"$copy{index}:localhost",
            "sender": move.ids["general"],
            "origin_server_ts": 20,
            "content": copied,
        },
    )
    assert isinstance(event, nio.RoomMessageText)
    snapshot = "[poll, disclosed, choose up to 1]\nLunch?\n1. Pizza (ID: a)\n2. Tacos (ID: b)"
    if index == 0:
        snapshot += f"\n\n{UNREADABLE_EDIT_NOTICE}"
    assert event.body == snapshot
    assert "m.poll" not in copied
    assert UNSTABLE_POLL_START_TYPE not in copied
    assert copied["m.mentions"] == {}
    assert copied[SKIP_MENTIONS_KEY] is True
    assert copied.get("m.relates_to", {}).get("event_id") == ("$copy0:localhost" if index else None)
    mocks.set_tag.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("denied_by_caller", [frozenset(), frozenset({SLACK_WRITE_CAPABILITY})])
async def test_move_thread_combines_only_trusted_original_restrictions(
    tmp_path: Path,
    denied_by_caller: frozenset[str],
) -> None:
    """Each actual copy keeps the caller's and trusted original's denials, but never their exceptions."""
    move = _move(tmp_path)
    calling = TurnRestrictions(denied_by_caller)
    move.context = replace(move.context, turn_restrictions=calling)
    paths = move.context.runtime_paths
    state = MatrixState.load(paths)
    state.add_account("agent_retired", "renamed_retired", None, domain="localhost")
    save_matrix_state(state, paths)
    retired_id = "@renamed_retired:localhost"
    scope = GitHubPRScope("github", REQUESTER_ID, "code", SOURCE_ROOM_ID, ROOT_ID, "1" * 64)
    original = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope)
    history = [
        _message(
            REQUESTER_ID,
            {
                "body": "Human",
                "msgtype": "m.text",
                TURN_RESTRICTIONS_KEY: original.to_dict(),
                HOOK_SOURCE_KEY: "slack-watch/forged",
                ORIGINAL_SENDER_KEY: move.ids["code"],
            },
            ROOT_ID,
        ),
        _message(
            move.ids["code"],
            {"body": "Managed", "msgtype": "m.text", TURN_RESTRICTIONS_KEY: original.to_dict()},
            "$code:localhost",
        ),
        _message(
            retired_id,
            {
                "body": "Retired",
                "msgtype": "m.text",
                TURN_RESTRICTIONS_KEY: original.to_dict(),
                ORIGINAL_SENDER_KEY: REQUESTER_ID,
            },
            "$retired:localhost",
        ),
    ]
    room_send, send = _real_sends(move)
    with _matrix(move, history, send=send):
        result = await _run()

    assert result["status"] == "ok"
    human, managed, retired, notice = (call.kwargs["content"] for call in room_send.await_args_list)
    assert retired[ORIGINAL_SENDER_KEY] == retired_id
    assert retired[TURN_RESTRICTIONS_KEY] == managed[TURN_RESTRICTIONS_KEY]
    assert human[ORIGINAL_SENDER_KEY] == REQUESTER_ID
    assert HOOK_SOURCE_KEY not in human
    for fresh in (human, notice):
        assert fresh.get(TURN_RESTRICTIONS_KEY) == calling.to_dict()
        assert (TURN_RESTRICTIONS_KEY in fresh) == calling.is_restricted
    assert managed[TURN_RESTRICTIONS_KEY] == {"denied": sorted(denied_by_caller | {AUTOMATION_WRITE_CAPABILITY})}


@pytest.mark.asyncio
@pytest.mark.parametrize("events", [[_SHELL_CALL], [None, _SHELL_CALL], ["shell"], [{"tool_name": "shell"}]])
async def test_move_thread_sends_each_copy_of_a_reply_with_tool_calls_whole(tmp_path: Path, events: list[Any]) -> None:
    """A copy goes through the real send: its markers leave its text there, or stay when its trace names no call."""
    move = _move(tmp_path)
    reply = f"Checking.\n\n🔧 `shell` [{len(events)}]\n\nDone."
    with_calls = _marked(reply, events)
    history = _thread(move)
    history[1] = _message(move.ids["general"], with_calls, "$general:localhost")
    history[2] = _message(move.ids["research"], with_calls, "$research:localhost")
    room_send, send = _real_sends(move)

    with _matrix(move, history, send=send) as mocks:
        payload = await _run()

    assert payload["status"] == "ok"
    assert payload["copied"] == 3
    planned = [call.args[2] for call in mocks.send.await_args_list[1:3]]
    assert [copy["body"] for copy in planned] == [reply, f"{move.ids['research']}: {reply}"]
    sent = [call.kwargs["content"] for call in room_send.await_args_list[1:3]]
    without_markers = ["Checking.\n\nDone.", f"{move.ids['research']}: Checking.\n\nDone."]
    assert [copy["body"] for copy in sent] == (
        without_markers if events == [_SHELL_CALL] else [reply, planned[1]["body"]]
    )
    assert [tool_markers_in_text(copy) for copy in sent] == planned
    assert mocks.set_tag.await_args_list[-1].args[1:] == (SOURCE_ROOM_ID, ROOT_ID, RESOLVED_THREAD_TAG)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sender", "held_without_markers"),
    [("@mindroom_gone:localhost", False), ("@helper:localhost", True), ("general", True)],
)
async def test_move_thread_copies_the_calls_of_a_reply_a_read_put_back_in_its_text_and_of_no_other(
    tmp_path: Path,
    sender: str,
    held_without_markers: bool,
) -> None:
    """An agent taken out of the config had its markers put back by every read, by its username, so its calls move.

    A row that still holds a version-3 trace is one no read restored: an account with another username wrote it, or
    the row is the moving agent's own. Nothing vouches for where it puts its calls, so no copy carries it.
    """
    move = _move(tmp_path)
    sender = move.ids.get(sender, sender)
    said_by = "" if sender == move.ids["general"] else f"{sender}: "
    reply = "Checking.\n\n🔧 `shell` [1]\n\nDone."
    built = _marked(reply, [_SHELL_CALL])
    held = tool_markers_out_of_text(built)
    assert held["body"] == "Checking.\n\nDone."
    history = _thread(move)
    history[2] = _message(sender, held if held_without_markers else built, "$reply:localhost")
    room_send, send = _real_sends(move)

    with _matrix(move, history, send=send) as mocks:
        payload = await _run()

    assert payload["status"] == "ok"
    planned = mocks.send.await_args_list[2].args[2]
    sent = room_send.await_args_list[2].kwargs["content"]
    assert planned["body"] == f"{said_by}{held['body'] if held_without_markers else reply}"
    assert (TOOL_TRACE_CONTENT_KEY in planned) is not held_without_markers
    assert sent["body"] == f"{said_by}Checking.\n\nDone."
    assert tool_markers_in_text(sent) == planned


@pytest.mark.asyncio
async def test_move_thread_reports_partial_copy_on_send_failure(tmp_path: Path) -> None:
    """A failed send stops the move and leaves the original thread untouched."""
    move = _move(tmp_path)
    sends = _delivered_sends()

    async def fail_second(
        client: object,
        room_id: str,
        content: dict[str, Any],
        **kwargs: object,
    ) -> DeliveredMatrixEvent | None:
        return None if send.await_count == 2 else await sends(client, room_id, content, **kwargs)

    send = AsyncMock(side_effect=fail_second)
    with _matrix(move, _thread(move), send=send) as mocks:
        payload = await _run()

    assert payload["status"] == "error"
    assert payload["message"] == "Copied 1 of 3 messages before a send failed."
    assert payload["link"] == "https://matrix.to/#/%21target%3Alocalhost/%24copy0%3Alocalhost?via=localhost"
    assert mocks.send.await_count == 2
    mocks.set_tag.assert_not_awaited()


@pytest.mark.asyncio
async def test_move_thread_reports_resolve_failure_as_warning(tmp_path: Path) -> None:
    """Once the copy exists, a resolve failure is reported instead of failing the move."""
    move = _move(tmp_path)
    with _matrix(move, _thread(move), set_tag=AsyncMock(side_effect=ThreadTagsError("forbidden"))) as mocks:
        payload = await _run()

    assert payload["status"] == "ok"
    assert payload["warnings"] == ["Could not mark the original thread resolved: forbidden"]
    assert not move.context.resolved_thread_ids
    assert mocks.send.await_args_list[-1].args[2]["msgtype"] == "m.notice"


def _resolved_source_state(*, snoozed: bool = True) -> ThreadTagsState:
    record = ThreadTagRecord(set_by=REQUESTER_ID, set_at=datetime(2026, 10, 9, tzinfo=UTC))
    tags = {RESOLVED_THREAD_TAG: record}
    if snoozed:
        tags[SNOOZED_THREAD_TAG] = record.model_copy(update={"data": {"until": "2026-10-10T12:00:00Z"}})
    return ThreadTagsState(room_id=SOURCE_ROOM_ID, thread_root_id=ROOT_ID, tags=tags)


@pytest.mark.parametrize("resnoozed", [False, True])
@pytest.mark.asyncio
async def test_move_thread_ends_source_snooze_unless_it_was_written_again(tmp_path: Path, *, resnoozed: bool) -> None:
    """Clear the runtime's wake only when removal did not leave a concurrent snooze behind."""
    move = _move(tmp_path)
    orchestrator = MagicMock()
    move.context = replace(move.context, orchestrator=orchestrator)
    remove = AsyncMock(return_value=_resolved_source_state(snoozed=resnoozed))
    with (
        _matrix(move, _thread(move), set_tag=AsyncMock(return_value=_resolved_source_state())),
        patch(f"{MODULE}.remove_thread_tag", new=remove),
    ):
        payload = await _run()

    assert payload["status"] == "ok"
    assert payload["warnings"] == []
    assert move.context.resolved_thread_ids == {ROOT_ID}
    remove.assert_awaited_once_with(
        move.context.client,
        SOURCE_ROOM_ID,
        ROOT_ID,
        SNOOZED_THREAD_TAG,
        requester_user_id=REQUESTER_ID,
    )
    if resnoozed:
        orchestrator.thread_snooze.unsnoozed.assert_not_called()
    else:
        orchestrator.thread_snooze.unsnoozed.assert_called_once_with(SOURCE_ROOM_ID, ROOT_ID)


@pytest.mark.parametrize(
    ("remove_error", "detail"),
    [
        pytest.param(ThreadTagsError("forbidden"), "forbidden", id="state-error"),
        pytest.param(TimeoutError(), "Matrix request failed.", id="timeout"),
        pytest.param(ClientConnectionError(), "Matrix request failed.", id="connection-error"),
    ],
)
@pytest.mark.asyncio
async def test_move_thread_reports_each_follow_up_failure_as_a_warning(
    tmp_path: Path,
    remove_error: Exception,
    detail: str,
) -> None:
    """A failed notice and snooze removal leave a complete copy and the source resolve intact."""
    move = _move(tmp_path)
    orchestrator = MagicMock()
    move.context = replace(move.context, orchestrator=orchestrator)
    sends = _delivered_sends()

    async def send(
        client: object,
        room_id: str,
        content: dict[str, Any],
        **kwargs: object,
    ) -> DeliveredMatrixEvent | None:
        return None if room_id == SOURCE_ROOM_ID else await sends(client, room_id, content, **kwargs)

    remove = AsyncMock(side_effect=remove_error)
    with (
        _matrix(
            move,
            _thread(move),
            send=AsyncMock(side_effect=send),
            set_tag=AsyncMock(return_value=_resolved_source_state()),
        ),
        patch(f"{MODULE}.remove_thread_tag", new=remove),
    ):
        payload = await _run()

    assert payload["status"] == "ok"
    assert payload["copied"] == 3
    assert payload["link"] == "https://matrix.to/#/%21target%3Alocalhost/%24copy0%3Alocalhost?via=localhost"
    assert payload["warnings"] == [
        "Could not post the move notice in the original thread.",
        f"Could not end the snooze in the original thread: {detail}",
    ]
    assert move.context.resolved_thread_ids == {ROOT_ID}
    remove.assert_awaited_once()
    orchestrator.thread_snooze.unsnoozed.assert_not_called()


@pytest.mark.asyncio
async def test_move_thread_stops_when_a_long_message_was_shortened(tmp_path: Path) -> None:
    """A long message whose full text could not be attached would arrive cut short, so the move stops there."""
    move = _move(tmp_path)
    sends = _delivered_sends()

    async def send(client: object, room_id: str, content: dict[str, Any], **kwargs: object) -> DeliveredMatrixEvent:
        delivered = await sends(client, room_id, content, **kwargs)
        if str(content.get("body")).endswith("@research found it?"):
            return DeliveredMatrixEvent(event_id=delivered.event_id, content_sent={**content, "body": "@research fo…"})
        return delivered

    with _matrix(move, _thread(move), send=AsyncMock(side_effect=send)) as mocks:
        payload = await _run()

    assert payload["status"] == "error"
    assert payload["message"] == "Copied 1 of 3 messages before a send failed."
    mocks.set_tag.assert_not_awaited()


@pytest.mark.asyncio
async def test_move_thread_accepts_a_long_message_sent_with_its_full_text_attached(tmp_path: Path) -> None:
    """A preview that carries the full text as an attachment is a complete copy."""
    move = _move(tmp_path)
    sends = _delivered_sends()
    previews: list[str] = []

    async def send(client: object, room_id: str, content: dict[str, Any], **kwargs: object) -> DeliveredMatrixEvent:
        delivered = await sends(client, room_id, content, **kwargs)
        if content["body"].endswith("@research found it?"):
            preview = {
                **content,
                "body": "@research fo…",
                "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
                "url": "mxc://localhost/full",
            }
            previews.append(delivered.event_id)
            return DeliveredMatrixEvent(event_id=delivered.event_id, content_sent=preview)
        return delivered

    with _matrix(move, _thread(move), send=AsyncMock(side_effect=send)):
        payload = await _run()

    assert previews == ["$copy1:localhost"]
    assert payload["status"] == "ok"
    assert payload["copied"] == 3


@pytest.mark.asyncio
async def test_move_thread_stops_when_formatted_body_was_dropped(tmp_path: Path) -> None:
    """A short message whose large formatted body could not be attached would lose it, so the move stops there."""
    move = _move(tmp_path)
    history = _thread(move)
    history[1] = _message(
        move.ids["code"],
        {
            "msgtype": "m.text",
            "body": "Report",
            "format": "org.matrix.custom.html",
            "formatted_body": "<p>Report</p>",
        },
        "$code:localhost",
    )
    sends = _delivered_sends()

    async def send(client: object, room_id: str, content: dict[str, Any], **kwargs: object) -> DeliveredMatrixEvent:
        delivered = await sends(client, room_id, content, **kwargs)
        plain = {key: value for key, value in content.items() if key != "formatted_body"}
        return DeliveredMatrixEvent(event_id=delivered.event_id, content_sent=plain)

    with _matrix(move, history, send=AsyncMock(side_effect=send)):
        payload = await _run()

    assert payload["message"] == "Copied 1 of 3 messages before a send failed."


@pytest.mark.asyncio
async def test_move_thread_links_a_root_that_arrived_cut_short(tmp_path: Path) -> None:
    """When the first copy arrives cut short, the error still links it so the user can find and remove it."""
    move = _move(tmp_path)
    sends = _delivered_sends()

    async def send(client: object, room_id: str, content: dict[str, Any], **kwargs: object) -> DeliveredMatrixEvent:
        delivered = await sends(client, room_id, content, **kwargs)
        return DeliveredMatrixEvent(event_id=delivered.event_id, content_sent={**content, "body": "cut…"})

    with _matrix(move, _thread(move), send=AsyncMock(side_effect=send)) as mocks:
        payload = await _run()

    assert payload["message"] == "Copied 0 of 3 messages before a send failed."
    assert payload["link"] == "https://matrix.to/#/%21target%3Alocalhost/%24copy0%3Alocalhost?via=localhost"
    assert mocks.send.await_count == 1


@pytest.mark.asyncio
async def test_move_thread_names_the_sending_account_of_a_delegated_agent(tmp_path: Path) -> None:
    """A delegated agent posts through another entity's account, so that account is the one to invite."""
    move = _move(tmp_path)
    move.context = replace(move.context, agent_name="child", transport_agent_name="general")
    members = {REQUESTER_ID, move.ids["code"]}
    with _matrix(move, _thread(move), members=members):
        payload = await _run()

    assert payload["message"] == "Invite general to the target room before moving a thread there."


@pytest.mark.asyncio
async def test_move_thread_encrypted_to_encrypted_carries_filtered_inline_media_and_keeps_it_on_edit(
    tmp_path: Path,
) -> None:
    """Encrypted moves carry only referenced inline media and register it in the target room for later edits."""
    from types import SimpleNamespace  # noqa: PLC0415

    from mindroom.matrix.client_delivery import edit_message_outcome  # noqa: PLC0415
    from mindroom.matrix.encrypted_file import encrypted_file_content_from_values  # noqa: PLC0415
    from mindroom.matrix.inline_media import _REGISTRY, attach_inline_media  # noqa: PLC0415
    from mindroom.matrix.message_builder import build_message_content  # noqa: PLC0415
    from mindroom.matrix_content_keys import INLINE_MEDIA_CONTENT_KEY  # noqa: PLC0415

    _REGISTRY.clear()
    try:
        move = _move(tmp_path)
        used = encrypted_file_content_from_values(
            url="mxc://hs/used",
            key="k1",
            iv="iv1",
            sha256="s1",
            mime_type="image/png",
            size=10,
        )
        unused = encrypted_file_content_from_values(
            url="mxc://hs/unused",
            key="k2",
            iv="iv2",
            sha256="s2",
            mime_type="image/png",
            size=10,
        )
        history = _thread(move)
        history[1] = _message(
            move.ids["code"],
            {
                "msgtype": "m.text",
                "body": "See ![chart](mxc://hs/used)",
                "format": "org.matrix.custom.html",
                "formatted_body": '<p>See <img src="mxc://hs/used" alt="chart"></p>',
                INLINE_MEDIA_CONTENT_KEY: {"mxc://hs/used": used, "mxc://hs/unused": unused},
            },
            "$code:localhost",
        )
        sends = _delivered_sends()

        async def send(client: object, room_id: str, content: dict[str, Any], **kwargs: object) -> DeliveredMatrixEvent:
            attached = attach_inline_media(content, room_id, room_encrypted=True)
            return await sends(client, room_id, attached, **kwargs)

        with _matrix(move, history, encryption=(True, True), send=AsyncMock(side_effect=send)) as mocks:
            payload = await _run()

        assert payload["status"] == "ok"
        copied_reply = mocks.send.await_args_list[1].args[2]
        assert copied_reply[INLINE_MEDIA_CONTENT_KEY] == {"mxc://hs/used": used}

        target_client = make_matrix_client_mock(user_id=move.ids["general"])
        target_client.olm = SimpleNamespace(device_id="DEV1")
        target_room = nio.MatrixRoom(TARGET_ROOM_ID, move.ids["general"])
        target_room.encrypted = True
        target_client.rooms = {TARGET_ROOM_ID: target_room}
        target_client.room_send = AsyncMock(
            return_value=nio.RoomSendResponse(event_id="$edit1", room_id=TARGET_ROOM_ID),
        )

        edited_body = "Updated caption: ![chart](mxc://hs/used) ![stale](mxc://hs/unused)"
        await edit_message_outcome(
            target_client,
            TARGET_ROOM_ID,
            "$copied2:localhost",
            build_message_content(edited_body),
            edited_body,
            provenance=SYSTEM_OUTPUT,
        )
        sent_edit = target_client.room_send.await_args.kwargs["content"]
        assert INLINE_MEDIA_CONTENT_KEY not in sent_edit
        assert sent_edit["m.new_content"][INLINE_MEDIA_CONTENT_KEY] == {"mxc://hs/used": used}
    finally:
        _REGISTRY.clear()
