"""Behavioral tests for agent-requested MindRoom Chat UI actions."""

from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, MagicMock

import nio
import pytest
from nio.api import RelationshipType
from pydantic import ValidationError
from structlog.testing import capture_logs

import mindroom.custom_tools.chat_ui as chat_ui_module
import mindroom.tools  # noqa: F401
from mindroom.constants import HOOK_SOURCE_KEY, TURN_RESTRICTIONS_KEY
from mindroom.custom_tools.chat_ui import ChatUITools, show_computer_once
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.large_messages import EDIT_MESSAGE_SIZE_LIMIT, calculate_event_size
from mindroom.matrix.message_builder import markdown_to_html
from mindroom.message_target import MessageTarget
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_access import validate_tool_arguments
from mindroom.tool_system.toolkits import toolkit_function_names
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, GitHubPRScope, TurnRestrictions
from tests.agent_tool_helpers import toolkit_offers
from tests.chat_ui_contract_fixture import (
    REQUESTER_ID,
    ROOM_ID,
    THREAD_ID,
)
from tests.chat_ui_contract_fixture import (
    make_chat_ui_context as _context,
)
from tests.chat_ui_contract_fixture import (
    sent_chat_ui_content as _sent_content,
)
from tests.reply_span_helpers import reply_span

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore
    from mindroom.reply_scope import SpanHandle
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


@pytest.fixture(autouse=True)
def _no_computer_shown_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test before any conversation has seen the agent's computer."""
    monkeypatch.setattr(chat_ui_module, "_SHOWN_COMPUTERS", {})


def test_chat_ui_tool_registered_and_exposes_only_bounded_arguments(tmp_path: Path) -> None:
    """The opt-in toolkit must not let the caller choose URLs, credentials, or identities."""
    context = _context(tmp_path)
    metadata = builtin_tool_registry().entries["chat_ui"]

    assert metadata.requires_room_context
    assert metadata.function_names == (
        "find_ui",
        "open_ui",
        "open_settings",
        "open_panel",
        "show_canvas",
        "read_canvas_state",
    )
    assert [(field.name, field.default) for field in metadata.config_fields] == [
        ("enable_show_canvas", False),
        ("enable_canvas_libraries", False),
        ("enable_canvas_remote_assets", False),
    ]
    assert sorted(ChatUITools().functions) == ["find_ui", "open_panel", "open_settings", "open_ui"]
    assert {"show_canvas", "read_canvas_state"} <= set(ChatUITools(enable_show_canvas=True).functions)
    assert isinstance(
        get_tool_by_name("chat_ui", context.runtime_paths, worker_target=None, tools=builtin_tool_registry()),
        ChatUITools,
    )
    assert tuple(inspect.signature(ChatUITools.open_settings).parameters) == ("self", "section", "setting")
    assert tuple(inspect.signature(ChatUITools.open_panel).parameters) == ("self", "panel")
    assert tuple(inspect.signature(ChatUITools.show_canvas).parameters) == (
        "self",
        "title",
        "html",
        "path",
        "canvas_event_id",
        "share_state",
        "inline",
        "raw",
        "width",
        "libraries",
    )
    assert inspect.signature(ChatUITools.show_canvas).parameters["inline"].default is False
    assert inspect.signature(ChatUITools.show_canvas).parameters["raw"].default is False
    assert inspect.signature(ChatUITools.show_canvas).parameters["width"].default is None
    assert inspect.signature(ChatUITools).parameters["enable_canvas_remote_assets"].default is False
    assert tuple(inspect.signature(ChatUITools.read_canvas_state).parameters) == ("self", "canvas_event_id")
    assert inspect.signature(ChatUITools.open_panel).parameters["panel"].default == "members"
    function = toolkit_offers(ChatUITools(), "open_panel")
    assert function.parameters["properties"]["panel"]["enum"] == ["members", "computer"]
    libraries = toolkit_offers(ChatUITools(enable_show_canvas=True), "show_canvas").parameters["properties"][
        "libraries"
    ]
    assert "chartjs" in json.dumps(libraries)
    assert ["chartjs", "d3", "mermaid", "katex"] in [
        schema.get("items", {}).get("enum") for schema in [libraries, *libraries.get("anyOf", [])]
    ]


def test_show_canvas_instructions_prefer_canvas_over_ascii_and_note_mermaid() -> None:
    """Canvas tool description prefers show_canvas over ASCII art while noting ```mermaid for simple diagrams."""
    default_toolkit = ChatUITools()
    canvas_toolkit = ChatUITools(enable_show_canvas=True)
    description = toolkit_offers(canvas_toolkit, "show_canvas").description or ""

    assert "show_canvas" not in default_toolkit.functions
    assert "show_canvas" not in default_toolkit.instructions
    assert "charts, diagrams" in description
    assert "Prefer show_canvas over ASCII art; use ```mermaid fences for simple inline diagrams." in description


def test_show_canvas_guidance_copies_place_as_a_standalone_paragraph() -> None:
    """The model gets placement guidance only in the offered Canvas tool schema."""
    toolkit = ChatUITools(enable_show_canvas=True)
    description = toolkit_offers(toolkit, "show_canvas").description or ""
    guidance = (
        "Use each returned `place` verbatim between related paragraphs in the final answer, alone between blank lines."
    )

    assert "one call per independent example" in description
    assert guidance in description
    assert "below your reply" not in description
    assert "`place`" not in toolkit.instructions
    assert "`place`" not in ChatUITools().instructions


def test_show_canvas_schema_documents_state_lifecycle_and_update_inputs() -> None:
    """Canvas schema tells models when to save/restore state and that updates still require html or path."""
    function = toolkit_offers(ChatUITools(enable_show_canvas=True), "show_canvas")
    description = function.description or ""
    props = function.parameters["properties"]

    assert "saveState(v) on change" in description
    assert "restore from window.mindroom.state on load" in description
    assert "(one required on update)" in props["html"]["description"]
    assert "(one required on update)" in props["path"]["description"]
    assert "in this conversation" in props["canvas_event_id"]["description"]
    assert "still needs html or path, cannot reopen unchanged" in props["canvas_event_id"]["description"]


def _configured_chat_ui(context: ToolRuntimeContext, overrides: dict[str, object]) -> ChatUITools:
    toolkit = get_tool_by_name(
        "chat_ui",
        context.runtime_paths,
        tool_config_overrides=overrides,
        worker_target=None,
        tools=builtin_tool_registry(),
    )
    assert isinstance(toolkit, ChatUITools)
    return toolkit


@pytest.mark.asyncio
async def test_excluding_legacy_settings_does_not_offer_a_bypass(tmp_path: Path) -> None:
    """Excluding the legacy function blocks its destinations without hiding open_ui or unrelated destinations."""
    context = _context(tmp_path)
    toolkit = _configured_chat_ui(context, {"exclude_tools": ["show_canvas", "open_settings"]})
    assert toolkit_function_names(toolkit) == ("find_ui", "open_ui", "open_panel")
    with tool_runtime_context(context):
        for destination in ("settings", "settings/notifications", "settings/general"):
            result = json.loads(await toolkit.open_ui(destination))
            assert result["status"] == "error"
            assert "open_settings" in result["message"]
        context.client.room_send.assert_not_awaited()
        assert json.loads(await toolkit.open_ui("page/usage"))["status"] == "ok"


@pytest.mark.asyncio
async def test_computer_request_sends_exact_wire_metadata_from_canonical_context(tmp_path: Path) -> None:
    """Changing any runtime-derived identity or canonical thread field must break this contract."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_panel(panel="computer"))

    assert result["status"] == "ok"
    content = _sent_content(context)
    expected = {
        "version": 1,
        "action": "show_computer",
        "requester_id": REQUESTER_ID,
        "agent_user_id": context.client.user_id,
        "room_id": ROOM_ID,
        "thread_id": THREAD_ID,
    }
    assert content["io.mindroom.ui_action"] == expected
    assert content["m.relates_to"] == {
        "rel_type": "m.thread",
        "event_id": THREAD_ID,
        "is_falling_back": False,
        "m.in_reply_to": {"event_id": "$request"},
    }
    assert content["msgtype"] == "m.notice"
    assert content["body"] == "Open this agent's worker computer in MindRoom Chat."
    context.conversation_reader.latest_thread_event_id.assert_not_awaited()
    assert result == {
        "action": "show_computer",
        "event_id": "$ui-action",
        "message": "UI action request sent.",
        "room_id": ROOM_ID,
        "status": "ok",
        "thread_id": THREAD_ID,
        "tool": "chat_ui",
    }


@pytest.mark.asyncio
async def test_ui_notice_survives_live_ingress_and_history_projection(tmp_path: Path) -> None:
    """The normal notice path must retain action metadata without creating agent work."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        await ChatUITools().open_panel(panel="computer")

    content = _sent_content(context)
    source = {
        "event_id": "$ui-action",
        "sender": context.client.user_id,
        "origin_server_ts": 1_000,
        "room_id": ROOM_ID,
        "type": "m.room.message",
        "content": content,
    }
    views = ingestion_timeline_views(
        room_id=ROOM_ID,
        source=source,
        provenance=nio.TimelineEventProvenance.LIVE,
    )

    assert views is not None
    inbound, projected = views
    assert inbound.kind is EventKind.MESSAGE
    assert inbound.event_class is EventClass.CONTEXT_ONLY
    assert projected is not None
    assert projected.content["io.mindroom.ui_action"] == content["io.mindroom.ui_action"]


@pytest.mark.asyncio
async def test_canvas_notice_and_its_edit_create_no_agent_work(tmp_path: Path) -> None:
    """A canvas and its in-place update are context for the agent, never a new turn."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context))
    context.client.room_send.side_effect = [
        nio.RoomSendResponse("$canvas-new", ROOM_ID),
        nio.RoomSendResponse("$canvas-edit", ROOM_ID),
    ]

    with tool_runtime_context(context):
        await ChatUITools().show_canvas(title="Plans", html="<p>1</p>")
    await _update(context)

    sent = [call.kwargs["content"] for call in context.client.room_send.await_args_list]
    assert "m.new_content" in sent[1]
    for event_id, content in zip(("$canvas-new", "$canvas-edit"), sent, strict=True):
        views = ingestion_timeline_views(
            room_id=ROOM_ID,
            source={
                "event_id": event_id,
                "sender": context.client.user_id,
                "origin_server_ts": 1_000,
                "room_id": ROOM_ID,
                "type": "m.room.message",
                "content": content,
            },
            provenance=nio.TimelineEventProvenance.LIVE,
        )
        assert views is not None
        assert views[0].event_class is EventClass.CONTEXT_ONLY


@pytest.mark.asyncio
@pytest.mark.parametrize("panel", ["members", "computer"])
async def test_room_level_request_uses_null_thread_without_relation(
    tmp_path: Path,
    panel: Literal["members", "computer"],
) -> None:
    """Room-level requests must not invent a thread root or Matrix relation."""
    context = _context(tmp_path, thread_id=None, reply_to_event_id=None)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_panel(panel=panel))

    assert result["status"] == "ok"
    content = _sent_content(context)
    expected = {
        "version": 1,
        "action": "open_panel" if panel == "members" else "show_computer",
        "requester_id": REQUESTER_ID,
        "agent_user_id": context.client.user_id,
        "room_id": ROOM_ID,
        "thread_id": None,
    }
    if panel == "members":
        expected["panel"] = "members"
    assert content["io.mindroom.ui_action"] == expected
    assert result["message"] == "UI action request sent."
    assert "m.relates_to" not in content
    assert result["thread_id"] is None


@pytest.mark.asyncio
async def test_room_version_12_room_without_a_server_name_gets_the_request(tmp_path: Path) -> None:
    """Room version 12 room IDs have no server name, and UI actions still reach the room."""
    room_id = "!nZYmvV0rQMLKHh5sSEhvOzXFF3rOsPDxzWkbWBAdZDM"
    context = _context(tmp_path, room_id=room_id)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_panel(panel="members"))

    assert result["status"] == "ok"
    assert _sent_content(context)["io.mindroom.ui_action"]["room_id"] == room_id


@pytest.mark.asyncio
async def test_thread_continuation_uses_latest_projected_event_for_fallback(tmp_path: Path) -> None:
    """A non-reply thread action must fall back to the latest event, not blindly to the root."""
    context = _context(tmp_path, reply_to_event_id=None)
    context.conversation_reader.latest_thread_event_id.return_value = "$latest"

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_panel(panel="computer"))

    assert result["status"] == "ok"
    assert _sent_content(context)["m.relates_to"] == {
        "rel_type": "m.thread",
        "event_id": THREAD_ID,
        "is_falling_back": True,
        "m.in_reply_to": {"event_id": "$latest"},
    }
    context.conversation_reader.latest_thread_event_id.assert_awaited_once_with(
        room_id=ROOM_ID,
        thread_id=THREAD_ID,
    )


@pytest.mark.asyncio
async def test_missing_thread_fallback_is_rejected_without_sending(tmp_path: Path) -> None:
    """A threaded action must not invent a fallback target when projection cannot resolve one."""
    context = _context(tmp_path, reply_to_event_id=None)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_panel(panel="computer"))

    assert result == {
        "action": "show_computer",
        "message": "Failed to resolve Matrix thread fallback for UI action request.",
        "room_id": ROOM_ID,
        "status": "error",
        "thread_id": THREAD_ID,
        "tool": "chat_ui",
    }
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "section",
    ["general", "account", "notifications", "devices", "emojis-stickers", "developer", "about"],
)
async def test_open_settings_emits_each_supported_section(tmp_path: Path, section: str) -> None:
    """Every documented settings destination must survive into the wire payload unchanged."""
    context = _context(tmp_path)

    function = toolkit_offers(ChatUITools(), "open_settings")
    validate_tool_arguments(function, {"section": section})
    with tool_runtime_context(context):
        result = json.loads(await function.entrypoint(section=section))

    content = _sent_content(context)
    assert content["io.mindroom.ui_action"] == {
        "version": 1,
        "action": "open_settings",
        "requester_id": REQUESTER_ID,
        "agent_user_id": context.client.user_id,
        "room_id": ROOM_ID,
        "thread_id": THREAD_ID,
        "section": section,
    }
    assert result["status"] == "ok"
    assert result["event_id"] == "$ui-action"


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"setting": None},
        {"section": "appearance", "setting": "theme"},
        {"section": "connections", "setting": "connectedAccounts"},
        {"section": "server-accounts"},
    ],
    ids=["default", "null-setting", "canonical-focus", "alias-focus", "new-section"],
)
def test_open_settings_schema_keeps_supported_catalog_calls(arguments: dict[str, object]) -> None:
    """The scheduler's argument schema accepts default, focused, aliased and canonical Settings calls."""
    validate_tool_arguments(toolkit_offers(ChatUITools(), "open_settings"), arguments)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("function_name", "arguments"),
    [
        ("open_settings", {"section": "security"}),
        ("open_panel", {"panel": "files"}),
        ("open_panel", {"panel": "browser"}),
        ("open_panel", {"panel": "settings"}),
    ],
)
async def test_invalid_action_argument_is_rejected_without_sending(
    tmp_path: Path,
    function_name: str,
    arguments: dict[str, str],
) -> None:
    """Unsupported UI targets must fail before they can become client instructions."""
    context = _context(tmp_path)
    function = toolkit_offers(ChatUITools(), function_name)

    with tool_runtime_context(context):
        if function_name == "open_panel":
            with pytest.raises(ValidationError, match="panel"):
                await function.entrypoint(**arguments)
        else:
            assert json.loads(await function.entrypoint(**arguments))["status"] == "error"

    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_runtime_context_is_rejected() -> None:
    """Detached calls must not accept caller-supplied routing as a substitute for runtime authority."""
    result = json.loads(await ChatUITools().open_panel(panel="computer"))

    assert result["status"] == "error"
    assert "runtime context" in result["message"]


@pytest.mark.asyncio
async def test_malformed_runtime_requester_is_rejected_without_sending(tmp_path: Path) -> None:
    """An invalid addressed-user identity must never be copied into trusted wire metadata."""
    context = replace(_context(tmp_path), requester_id="not-a-matrix-user")

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_panel(panel="computer"))

    assert result["status"] == "error"
    assert "requester" in result["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "message_fragment"),
    [
        (
            MessageTarget(
                room_id="room-without-matrix-sigil",
                source_thread_id=THREAD_ID,
                resolved_thread_id=THREAD_ID,
                reply_to_event_id="$request",
                session_id="invalid-room-context",
            ),
            "room context",
        ),
        (
            MessageTarget(
                room_id=ROOM_ID,
                source_thread_id="thread-without-matrix-sigil",
                resolved_thread_id="thread-without-matrix-sigil",
                reply_to_event_id="$request",
                session_id="invalid-thread-context",
            ),
            "thread context",
        ),
        (
            MessageTarget(
                room_id=ROOM_ID,
                source_thread_id=THREAD_ID,
                resolved_thread_id=THREAD_ID,
                reply_to_event_id="reply-without-matrix-sigil",
                session_id="invalid-reply-context",
            ),
            "reply context",
        ),
    ],
)
async def test_malformed_matrix_target_is_rejected_without_sending(
    tmp_path: Path,
    target: MessageTarget,
    message_fragment: str,
) -> None:
    """Malformed runtime routing must fail before the Matrix delivery boundary."""
    context = replace(_context(tmp_path), target=target)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_panel(panel="computer"))

    assert result["status"] == "error"
    assert message_fragment in result["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_transport_agent_mismatch_is_rejected_without_sending(tmp_path: Path) -> None:
    """A delegated agent must not point a UI request at its transport agent's worker."""
    context = _context(tmp_path, transport_agent_name="router")

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_panel(panel="computer"))

    assert result["status"] == "error"
    assert "transport identity" in result["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_sender_mismatch_is_rejected_without_sending(tmp_path: Path) -> None:
    """Metadata agent identity must equal both the configured agent and actual Matrix sender."""
    context = _context(tmp_path)
    context.client.user_id = "@mindroom_other:example.org"

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_panel(panel="computer"))

    assert result["status"] == "error"
    assert "Matrix sender" in result["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_context_is_rejected_without_sending(tmp_path: Path) -> None:
    """A team has no single agent worker identity for the client to select."""
    context = _context(tmp_path, agent_name="research", include_team=True)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_panel(panel="computer"))

    assert result["status"] == "error"
    assert "configured agent" in result["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_delivery_failure_returns_error_without_claiming_the_ui_opened(tmp_path: Path) -> None:
    """A failed Matrix send must not be reported as a sent or opened UI request."""
    context = _context(tmp_path)
    context.client.room_send.return_value = object()

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_settings())

    assert result == {
        "action": "open_settings",
        "message": "Failed to send the UI action request.",
        "room_id": ROOM_ID,
        "status": "error",
        "thread_id": THREAD_ID,
        "tool": "chat_ui",
    }
    assert "opened" not in json.dumps(result).lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("panel", ["members", "computer", "browser"])
async def test_panel_rejects_unexpected_url_without_sending(tmp_path: Path, panel: str) -> None:
    """Panel requests cannot smuggle navigation or endpoints through extra arguments."""
    context = _context(tmp_path)
    function = toolkit_offers(ChatUITools(), "open_panel")
    with tool_runtime_context(context), pytest.raises(ValidationError, match="url"):
        await function.entrypoint(panel=panel, url="https://example.org")
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_members_request_keeps_thread_transport_and_truthful_result(tmp_path: Path) -> None:
    """The default Members action must retain its existing wire shape and canonical thread."""
    context = _context(tmp_path)
    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_panel())
    assert _sent_content(context)["io.mindroom.ui_action"] == {
        "version": 1,
        "action": "open_panel",
        "panel": "members",
        "requester_id": REQUESTER_ID,
        "agent_user_id": context.client.user_id,
        "room_id": ROOM_ID,
        "thread_id": THREAD_ID,
    }
    assert result["status"] == "ok"
    assert result["message"] == "UI action request sent."


def _show_computer_metadata(context: ToolRuntimeContext, thread_id: str | None) -> dict[str, object]:
    return {
        "version": 1,
        "action": "show_computer",
        "requester_id": REQUESTER_ID,
        "agent_user_id": context.client.user_id,
        "room_id": ROOM_ID,
        "thread_id": thread_id,
    }


@pytest.mark.asyncio
async def test_show_computer_once_sends_the_show_computer_notice_once_per_thread(tmp_path: Path) -> None:
    """The first browser use announces the computer with the notice open_panel(panel='computer') sends, once."""
    announced = _context(tmp_path)
    explicit = _context(tmp_path)

    with tool_runtime_context(announced), capture_logs() as logs:
        await show_computer_once()
        await show_computer_once()
    with tool_runtime_context(explicit):
        await ChatUITools().open_panel(panel="computer")

    assert [log for log in logs if log["log_level"] == "warning"] == []
    announced.client.room_send.assert_awaited_once()
    content = _sent_content(announced)
    assert content == _sent_content(explicit)
    assert content["io.mindroom.ui_action"] == _show_computer_metadata(announced, THREAD_ID)
    assert content["msgtype"] == "m.notice"
    assert content["body"] == "Open this agent's worker computer in MindRoom Chat."


@pytest.mark.asyncio
async def test_explicit_computer_request_without_a_reply_identity_still_sends(tmp_path: Path) -> None:
    """Without a reply identity to compare, an explicit request sends even after the browser notice."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        await show_computer_once()
        result = json.loads(await ChatUITools().open_panel(panel="computer"))

    assert result["status"] == "ok"
    assert context.client.room_send.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["browser", "explicit"])
async def test_one_turn_sends_one_computer_notice(
    tmp_path: Path,
    first: str,
) -> None:
    """An agent that browses and shows its computer in the same reply posts one notice, in either order."""
    context = replace(_context(tmp_path), correlation_id="$turn")
    delivered = context.client.room_send.return_value

    async def slow_send(*_args: object, **_kwargs: object) -> object:
        await asyncio.sleep(0)
        return delivered

    context.client.room_send.side_effect = slow_send

    with tool_runtime_context(context):
        calls = [show_computer_once(), ChatUITools().open_panel(panel="computer")]
        if first == "explicit":
            calls.reverse()
        results = await asyncio.gather(*calls)
        repeated = json.loads(await ChatUITools().open_panel(panel="computer"))

    context.client.room_send.assert_awaited_once()
    assert repeated["status"] == "ok"
    assert all(json.loads(result)["status"] == "ok" for result in results if result is not None)


@pytest.mark.asyncio
async def test_a_racing_request_sends_when_the_announcement_fails(tmp_path: Path) -> None:
    """A notice that is not delivered does not count as shown, even for a request that waited on it."""
    context = replace(_context(tmp_path), correlation_id="$turn")
    delivered = context.client.room_send.return_value
    responses = [object(), delivered]

    async def send(*_args: object, **_kwargs: object) -> object:
        await asyncio.sleep(0)
        return responses.pop(0)

    context.client.room_send.side_effect = send

    with tool_runtime_context(context):
        _announced, explicit = await asyncio.gather(show_computer_once(), ChatUITools().open_panel(panel="computer"))

    assert context.client.room_send.await_count == 2
    assert json.loads(explicit)["message"] == "UI action request sent."


@pytest.mark.asyncio
async def test_a_cancelled_request_does_not_count_as_shown(tmp_path: Path) -> None:
    """Stopping a reply while its notice is sending lets the next browser call announce the computer."""
    context = replace(_context(tmp_path), correlation_id="$turn")
    delivered = context.client.room_send.return_value
    sending = asyncio.Event()

    async def stalled_send(*_args: object, **_kwargs: object) -> object:
        sending.set()
        await asyncio.Event().wait()
        return delivered

    context.client.room_send.side_effect = stalled_send

    with tool_runtime_context(context):
        request = asyncio.create_task(ChatUITools().open_panel(panel="computer"))
        await sending.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        context.client.room_send.side_effect = None
        await show_computer_once()

    assert context.client.room_send.await_count == 2


@pytest.mark.asyncio
async def test_a_later_turn_can_show_the_computer_again(tmp_path: Path) -> None:
    """A reply after the one that announced the computer can show it again, for example for a login."""
    context = _context(tmp_path)

    with tool_runtime_context(replace(context, correlation_id="$first-turn")):
        await show_computer_once()
    with tool_runtime_context(replace(context, correlation_id="$second-turn")):
        assert json.loads(await ChatUITools().open_panel(panel="computer"))["status"] == "ok"

    assert context.client.room_send.await_count == 2


@pytest.mark.asyncio
async def test_show_computer_once_announces_each_thread_and_the_room_timeline(tmp_path: Path) -> None:
    """Each thread, and the room timeline itself, gets its own single announcement."""
    contexts = [
        (_context(tmp_path), THREAD_ID),
        (_context(tmp_path, thread_id="$other-root"), "$other-root"),
        (_context(tmp_path, thread_id=None, reply_to_event_id=None), None),
    ]
    assert len({context.client.user_id for context, _thread_id in contexts}) == 1

    for context, _thread_id in contexts:
        with tool_runtime_context(context):
            await show_computer_once()
            await show_computer_once()

    for context, thread_id in contexts:
        context.client.room_send.assert_awaited_once()
        assert _sent_content(context)["io.mindroom.ui_action"] == _show_computer_metadata(context, thread_id)
    assert "m.relates_to" not in _sent_content(contexts[2][0])


@pytest.mark.asyncio
@pytest.mark.parametrize("alice_shows", ["explicitly", "by browsing"])
async def test_each_requester_in_a_thread_gets_one_announcement(tmp_path: Path, alice_shows: str) -> None:
    """Each requester has their own computer, so one requester's notice does not cover another's."""
    bob_id = "@bob:example.org"
    alice = _context(tmp_path)
    bob = _context(tmp_path, requester_id=bob_id)
    assert alice.client.user_id == bob.client.user_id

    with tool_runtime_context(alice):
        if alice_shows == "explicitly":
            await ChatUITools().open_panel(panel="computer")
        await show_computer_once()
        await show_computer_once()
    with tool_runtime_context(bob):
        await show_computer_once()
        await show_computer_once()

    for context, requester_id in ((alice, REQUESTER_ID), (bob, bob_id)):
        context.client.room_send.assert_awaited_once()
        assert _sent_content(context)["io.mindroom.ui_action"]["requester_id"] == requester_id
        assert _sent_content(context)["io.mindroom.ui_action"]["thread_id"] == THREAD_ID


@pytest.mark.asyncio
async def test_explicit_computer_request_suppresses_the_announcement(tmp_path: Path) -> None:
    """A conversation the agent already showed its computer to gets no second notice from browsing."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        assert json.loads(await ChatUITools().open_panel(panel="computer"))["status"] == "ok"
        await show_computer_once()

    context.client.room_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_announcement_is_retried(tmp_path: Path) -> None:
    """A notice that was not delivered does not count, so the next browser call tries again."""
    context = _context(tmp_path)
    delivered = context.client.room_send.return_value
    context.client.room_send.return_value = object()

    with tool_runtime_context(context):
        await show_computer_once()
        context.client.room_send.return_value = delivered
        await show_computer_once()
        await show_computer_once()

    assert context.client.room_send.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("context_arguments", "undelivered", "reason"),
    [
        ({}, True, "Failed to send the UI action request."),
        ({"reply_to_event_id": None}, False, "Failed to resolve Matrix thread fallback for UI action request."),
    ],
    ids=["delivery-failed", "thread-fallback-unresolved"],
)
async def test_undelivered_announcement_logs_a_warning(
    tmp_path: Path,
    context_arguments: dict[str, None],
    undelivered: bool,
    reason: str,
) -> None:
    """A notice that cannot be sent is logged with the reason, so the silent retries are traceable."""
    context = _context(tmp_path, **context_arguments)
    if undelivered:
        context.client.room_send.return_value = object()

    with tool_runtime_context(context), capture_logs() as logs:
        await show_computer_once()

    warnings = [log for log in logs if log["event"] == "The worker computer notice was not delivered"]
    assert [(log["log_level"], log["reason"], log["room_id"], log["thread_id"]) for log in warnings] == [
        ("warning", reason, ROOM_ID, THREAD_ID),
    ]


@pytest.mark.asyncio
async def test_concurrent_first_uses_send_one_notice(tmp_path: Path) -> None:
    """Two browser calls racing in one thread send a single notice."""
    context = _context(tmp_path)
    delivered = context.client.room_send.return_value

    async def slow_send(*_args: object, **_kwargs: object) -> object:
        await asyncio.sleep(0)
        return delivered

    context.client.room_send.side_effect = slow_send

    with tool_runtime_context(context):
        await asyncio.gather(show_computer_once(), show_computer_once())

    context.client.room_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_show_computer_once_ignores_invalid_contexts(tmp_path: Path) -> None:
    """Without a runtime context, or for a team, nothing is sent and nothing is raised."""
    await show_computer_once()
    team = _context(tmp_path, agent_name="research", include_team=True)

    with tool_runtime_context(team):
        await show_computer_once()

    team.client.room_send.assert_not_awaited()


CANVAS_HTML = "<button onclick=\"mindroom.submit({plan: 'pro'}, {label: 'Pro'})\">Pro</button>"
CANVAS_BODY = "Interactive panel: Plans. Open it in MindRoom Chat to respond."


def _canvas_source(
    context: ToolRuntimeContext,
    *,
    content: dict[str, object] | None = None,
    **metadata: object,
) -> dict[str, object]:
    return {
        "type": "m.room.message",
        "event_id": "$canvas",
        "sender": context.client.user_id,
        "content": {
            "msgtype": "m.notice",
            "body": CANVAS_BODY,
            "m.relates_to": {"rel_type": "m.thread", "event_id": THREAD_ID},
            "io.mindroom.ui_action": {
                "version": 1,
                "action": "show_canvas",
                "requester_id": REQUESTER_ID,
                "agent_user_id": context.client.user_id,
                "room_id": ROOM_ID,
                "thread_id": THREAD_ID,
                "canvas": {"title": "Plans", "html": "<p>1</p>"},
                **metadata,
            },
            **(content or {}),
        },
    }


def _serve_event(
    context: ToolRuntimeContext,
    source: dict[str, object],
    *,
    sender: str | None = None,
    undecryptable: bool = False,
) -> None:
    source = {**source, "sender": sender or source["sender"], "origin_server_ts": 1_000}
    if undecryptable:
        event = MagicMock(spec=nio.MegolmEvent)
        event.source = source
    else:
        # nio parses the source as it would from the server (a redacted source becomes a RedactedEvent).
        event = nio.Event.parse_event(source)
    response = nio.RoomGetEventResponse()
    response.event = event
    context.client.room_get_event = AsyncMock(return_value=response)


async def _update(context: ToolRuntimeContext, *, html: str = "<p>2</p>") -> dict[str, object]:
    with tool_runtime_context(context):
        return json.loads(await ChatUITools().show_canvas(title="Plans", html=html, canvas_event_id="$canvas"))


@pytest.mark.asyncio
async def test_canvas_request_carries_title_and_html_in_the_ui_action(tmp_path: Path) -> None:
    """Chat renders exactly what the agent wrote; identities still come from the runtime."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="  Plans  ", html=CANVAS_HTML))

    content = _sent_content(context)
    assert content["msgtype"] == "m.notice"
    assert content["body"] == CANVAS_BODY
    assert content["formatted_body"] == CANVAS_BODY
    assert content["io.mindroom.ui_action"] == {
        "version": 1,
        "action": "show_canvas",
        "requester_id": REQUESTER_ID,
        "agent_user_id": context.client.user_id,
        "room_id": ROOM_ID,
        "thread_id": THREAD_ID,
        "canvas": {"title": "Plans", "html": CANVAS_HTML},
    }
    assert content["m.relates_to"]["rel_type"] == "m.thread"
    assert content["m.relates_to"]["event_id"] == THREAD_ID
    assert result["status"] == "ok"
    assert result["event_id"] == "$ui-action"


@pytest.mark.asyncio
async def test_canvas_fallback_shows_the_title_as_text(tmp_path: Path) -> None:
    """Markdown or HTML in a title is shown literally by other clients."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        await ChatUITools().show_canvas(title="*Pick* <b>one</b>", html="<p>1</p>")

    content = _sent_content(context)
    assert content["formatted_body"] == (
        "Interactive panel: *Pick* &lt;b&gt;one&lt;/b&gt;. Open it in MindRoom Chat to respond."
    )


@pytest.mark.asyncio
async def test_empty_canvas_event_id_shows_a_new_canvas(tmp_path: Path) -> None:
    """Models often send an empty string for an omitted optional argument."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Plans", html="<p>1</p>", canvas_event_id=""))

    assert result["status"] == "ok"
    assert "m.new_content" not in _sent_content(context)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("title", "html", "canvas_event_id", "message"),
    [
        ("", "<p></p>", None, "one line"),
        ("Two\nlines", "<p></p>", None, "one line"),
        ("Carriage\rreturn", "<p></p>", None, "one line"),
        ("Line\u2028separator", "<p></p>", None, "one line"),
        ("x" * 121, "<p></p>", None, "one line"),
        ("\U0001f600" * 61, "<p></p>", None, "one line"),
        ("Bell\x07", "<p></p>", None, "control characters"),
        ("Lone \ud800 surrogate", "<p></p>", None, "valid text"),
        ("Plans", "   ", None, "must not be empty"),
        ("Plans", "<p></p>", "canvas" * 6000, "earlier show_canvas call"),
    ],
)
async def test_invalid_canvas_is_rejected_without_sending(
    tmp_path: Path,
    title: str,
    html: str,
    canvas_event_id: str | None,
    message: str,
) -> None:
    """The agent gets an actionable error instead of an empty or malformed panel."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        result = json.loads(
            await ChatUITools().show_canvas(title=title, html=html, canvas_event_id=canvas_event_id),
        )

    assert result["status"] == "error"
    assert message in result["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("title", ["\U0001f469\u200d\U0001f4bb Coding", "Q3\u00a0report", "Ship\u00adping"])
async def test_titles_with_joined_emoji_and_typographic_spaces_are_accepted(tmp_path: Path, title: str) -> None:
    """Zero-width joiners, no-break spaces, and soft hyphens are ordinary in titles."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title=title, html="<p>1</p>"))

    assert result["status"] == "ok"
    assert _sent_content(context)["io.mindroom.ui_action"]["canvas"]["title"] == title


@pytest.mark.asyncio
async def test_title_limit_counts_utf16_units_like_chat(tmp_path: Path) -> None:
    """Sixty emoji are 120 UTF-16 units, the longest title both sides accept."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="\U0001f600" * 60, html="<p>1</p>"))

    assert result["status"] == "ok"


def _serve_upload(context: ToolRuntimeContext, mxc_uri: str = "mxc://example.org/canvas") -> None:
    context.client.upload = AsyncMock(return_value=(nio.UploadResponse.from_dict({"content_uri": mxc_uri}), None))


@pytest.mark.asyncio
@pytest.mark.parametrize("html", ["x" * 26_000, "\U0001f600" * 2_500, '"' * 13_000])
async def test_large_canvas_is_uploaded_and_referenced(tmp_path: Path, html: str) -> None:
    """A page whose edit would not fit travels as media; the event keeps only a reference."""
    context = _context(tmp_path)
    _serve_upload(context)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Big", html=html))

    assert result["status"] == "ok"
    upload = context.client.upload.await_args.kwargs
    assert upload["content_type"] == "text/html"
    assert upload["filesize"] == len(html.encode("utf-8"))
    assert upload["data_provider"](None, None).read() == html.encode("utf-8")
    canvas = _sent_content(context)["io.mindroom.ui_action"]["canvas"]
    assert canvas == {
        "title": "Big",
        "document": {"mimetype": "text/html", "size": len(html.encode("utf-8")), "url": "mxc://example.org/canvas"},
    }


@pytest.mark.asyncio
async def test_canvas_over_the_page_limit_is_rejected(tmp_path: Path) -> None:
    """Pages above 4 MB are refused before anything is uploaded or sent."""
    context = _context(tmp_path)
    context.client.upload = AsyncMock()

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Huge", html="x" * (4 * 1024 * 1024 + 1)))

    assert result["status"] == "error"
    assert "limit" in result["message"]
    context.client.upload.assert_not_awaited()
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_canvas_upload_is_reported(tmp_path: Path) -> None:
    """A page that could not be uploaded is not reported as shown."""
    context = _context(tmp_path)
    context.client.upload = AsyncMock(return_value=(nio.UploadError("no space"), None))

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Big", html="x" * 26_000))

    assert result == {
        "action": "show_canvas",
        "message": "Failed to upload the canvas page.",
        "status": "error",
        "tool": "chat_ui",
    }
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_canvas_just_under_the_edit_ceiling_stays_inline(tmp_path: Path) -> None:
    """A page that fits as a later edit is carried inside the event."""
    context = _context(tmp_path)
    context.client.upload = AsyncMock()

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Big", html="x" * 23_000))

    assert result["status"] == "ok"
    assert _sent_content(context)["io.mindroom.ui_action"]["canvas"]["html"] == "x" * 23_000
    context.client.upload.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("html", [None, ""])
async def test_canvas_from_a_workspace_file(tmp_path: Path, html: str | None) -> None:
    """Agents can show a page they keep in their workspace, such as slides they are building."""
    workspace = tmp_path / "workspace"
    (workspace / "slides").mkdir(parents=True)
    (workspace / "slides" / "deck.html").write_text("<section>Slide 1</section>", encoding="utf-8")
    context = _context(tmp_path)

    with tool_runtime_context(context):
        result = json.loads(
            await ChatUITools(tool_output_workspace_root=workspace).show_canvas(
                title="Deck",
                html=html,
                path="slides/deck.html",
            ),
        )

    assert result["status"] == "ok"
    assert _sent_content(context)["io.mindroom.ui_action"]["canvas"] == {
        "title": "Deck",
        "html": "<section>Slide 1</section>",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup", "path", "message"),
    [
        (None, "missing.html", "must be an existing file"),
        (None, "../outside.html", "Canvas path"),
        ("binary", "deck.html", "UTF-8"),
        ("empty", "deck.html", "empty"),
    ],
)
async def test_canvas_path_is_confined_to_readable_workspace_text(
    tmp_path: Path,
    setup: str | None,
    path: str,
    message: str,
) -> None:
    """Paths follow the agent's file access and must name a non-empty UTF-8 file."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (tmp_path / "outside.html").write_text("<p>secret</p>", encoding="utf-8")
    if setup == "binary":
        (workspace / "deck.html").write_bytes(b"\xff\xfe\x00")
    if setup == "empty":
        (workspace / "deck.html").write_text("  ", encoding="utf-8")
    context = _context(tmp_path)

    with tool_runtime_context(context):
        result = json.loads(
            await ChatUITools(tool_output_workspace_root=workspace).show_canvas(title="Deck", path=path),
        )

    assert result["status"] == "error"
    assert message in result["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("html", "path"), [(None, None), ("<p>1</p>", "deck.html"), ("", "")])
async def test_canvas_needs_exactly_one_page_source(tmp_path: Path, html: str | None, path: str | None) -> None:
    """Either inline HTML or a workspace path, never both or neither."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Deck", html=html, path=path))

    assert result["message"] == "Give exactly one of html or path."
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("html", "path"), [(None, None), ("", "")])
async def test_canvas_update_without_page_source_explains_cannot_reopen_unchanged(
    tmp_path: Path,
    html: str | None,
    path: str | None,
) -> None:
    """Passing canvas_event_id alone tells the model it cannot reopen an unchanged canvas."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        missing = json.loads(await ChatUITools().show_canvas(canvas_event_id="$canvas", html=html, path=path))
        both = json.loads(
            await ChatUITools().show_canvas(canvas_event_id="$canvas", html="<p>1</p>", path="deck.html"),
        )

    assert missing["message"] == (
        "Give exactly one of html or path. canvas_event_id replaces content in place and cannot reopen an "
        "unchanged canvas; pass html or path to update it, or tell the user to select it in the room header."
    )
    assert both["message"] == "Give exactly one of html or path."
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_canvas_update_edits_the_agents_own_canvas_in_place(tmp_path: Path) -> None:
    """A multi-step flow keeps one timeline card; only the replacement carries the new page."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context))
    context.client.room_send.return_value = nio.RoomSendResponse("$edit", ROOM_ID)

    result = await _update(context)

    content = _sent_content(context)
    assert content == {
        "msgtype": "m.notice",
        "body": f"* {CANVAS_BODY}",
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$canvas"},
        "m.new_content": {
            "msgtype": "m.notice",
            "body": CANVAS_BODY,
            "format": "org.matrix.custom.html",
            "formatted_body": CANVAS_BODY,
            "io.mindroom.ui_action": {
                "version": 1,
                "action": "show_canvas",
                "requester_id": REQUESTER_ID,
                "agent_user_id": context.client.user_id,
                "room_id": ROOM_ID,
                "thread_id": THREAD_ID,
                "canvas": {"title": "Plans", "html": "<p>2</p>"},
            },
        },
    }
    assert result == {
        "action": "show_canvas",
        "event_id": "$canvas",
        "message": "Canvas update sent.",
        "revision_event_id": "$edit",
        "room_id": ROOM_ID,
        "status": "ok",
        "thread_id": THREAD_ID,
        "tool": "chat_ui",
    }


@pytest.mark.asyncio
async def test_chat_ui_posts_and_canvas_edits_carry_derived_turn_restrictions(tmp_path: Path) -> None:
    """A new UI action and both halves of a canvas edit carry denials, not the calling turn's PR scope."""
    context = _context(tmp_path, event_id="$canvas")
    scope = GitHubPRScope("github", context.requester_id, context.agent_name, ROOM_ID, THREAD_ID, "1" * 64)
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope)
    context = replace(context, turn_restrictions=restrictions)
    tool = ChatUITools(enable_show_canvas=True)
    with tool_runtime_context(context):
        assert json.loads(await tool.show_canvas(title="Plans", html="<p>1</p>"))["status"] == "ok"
    posted = _sent_content(context)
    assert posted[TURN_RESTRICTIONS_KEY] == restrictions.derived().to_dict()
    _serve_event(context, _canvas_source(context, content=posted))
    context.client.room_send.return_value = nio.RoomSendResponse("$edit", ROOM_ID)

    assert (await _update(context))["status"] == "ok"
    edit = _sent_content(context)
    replacement = edit["m.new_content"]
    assert isinstance(replacement, dict)
    assert edit[TURN_RESTRICTIONS_KEY] == replacement[TURN_RESTRICTIONS_KEY] == posted[TURN_RESTRICTIONS_KEY]


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["typed", "legacy"])
async def test_canvas_update_keeps_original_denials_in_an_unrestricted_turn(tmp_path: Path, *, legacy: bool) -> None:
    """Reusing the original title must not clear its denials or copy its GitHub exception."""
    context = _context(tmp_path)
    scope = GitHubPRScope("gh", context.requester_id, context.agent_name, ROOM_ID, THREAD_ID, "1" * 64)
    policy = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope)
    original = {HOOK_SOURCE_KEY: "event_source:github:gh"} if legacy else {TURN_RESTRICTIONS_KEY: policy.to_dict()}
    _serve_event(context, _canvas_source(context, content=original))
    context.client.room_send.return_value = nio.RoomSendResponse("$edit", ROOM_ID)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(html="<p>2</p>", canvas_event_id="$canvas"))

    assert result["status"] == "ok"
    edit = _sent_content(context)
    replacement = edit["m.new_content"]
    assert replacement["body"] == CANVAS_BODY
    assert edit[TURN_RESTRICTIONS_KEY] == replacement[TURN_RESTRICTIONS_KEY] == policy.derived().to_dict()


@pytest.mark.asyncio
async def test_canvas_update_without_a_title_keeps_the_first_title(tmp_path: Path) -> None:
    """An update may omit the title; a new canvas may not."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context))
    context.client.room_send.return_value = nio.RoomSendResponse("$edit", ROOM_ID)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(html="<p>2</p>", canvas_event_id="$canvas"))
        missing = json.loads(await ChatUITools().show_canvas(html="<p>2</p>"))

    assert result["status"] == "ok"
    replacement = _sent_content(context)["m.new_content"]
    assert replacement["body"] == CANVAS_BODY
    assert replacement["io.mindroom.ui_action"]["canvas"] == {"title": "Plans", "html": "<p>2</p>"}
    assert missing["status"] == "error"
    assert "Canvas title must be one line" in missing["message"]


@pytest.mark.asyncio
async def test_canvas_update_without_a_title_needs_a_valid_first_title(tmp_path: Path) -> None:
    """A canvas whose first title is unusable needs a title on every update."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context, canvas={"title": "", "html": "<p>1</p>"}))
    context.client.room_send.return_value = nio.RoomSendResponse("$edit", ROOM_ID)

    with tool_runtime_context(context):
        missing = json.loads(await ChatUITools().show_canvas(html="<p>2</p>", canvas_event_id="$canvas"))
        given = json.loads(await ChatUITools().show_canvas(title="Seats", html="<p>2</p>", canvas_event_id="$canvas"))

    assert missing["status"] == "error"
    assert "Canvas title must be one line" in missing["message"]
    assert given["status"] == "ok"
    assert _sent_content(context)["m.new_content"]["io.mindroom.ui_action"]["canvas"]["title"] == "Seats"


@pytest.mark.asyncio
async def test_room_level_canvas_can_be_updated_from_the_thread_its_answer_started(tmp_path: Path) -> None:
    """The user's reply to a room-level canvas starts a thread; the edit keeps the canvas room-level."""
    context = _context(tmp_path)
    source = _canvas_source(context, thread_id=None)
    del source["content"]["m.relates_to"]
    _serve_event(context, source)

    result = await _update(context)

    assert result["status"] == "ok"
    assert _sent_content(context)["m.new_content"]["io.mindroom.ui_action"]["thread_id"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "content", "sender", "message"),
    [
        ({}, {}, "@mindroom_other:example.org", "Only your own canvases"),
        ({"action": "show_computer"}, {}, None, "Only your own canvases"),
        ({"version": 2}, {}, None, "Only your own canvases"),
        ({"agent_user_id": "@mindroom_other:example.org"}, {}, None, "Only your own canvases"),
        ({}, {"msgtype": "m.text"}, None, "Only your own canvases"),
        ({}, {"m.relates_to": {"rel_type": "m.replace", "event_id": "$older"}}, None, "is a revision of a canvas"),
        ({"requester_id": "@bob:example.org"}, {}, None, "another conversation"),
        ({"room_id": "!other:example.org"}, {}, None, "another conversation"),
        ({"thread_id": "$other"}, {}, None, "another conversation"),
    ],
)
async def test_canvas_update_rejects_targets_outside_this_agents_conversation(
    tmp_path: Path,
    metadata: dict[str, object],
    content: dict[str, object],
    sender: str | None,
    message: str,
) -> None:
    """An agent cannot rewrite another agent's, another person's, or another thread's panel."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context, content=content, **metadata), sender=sender)

    result = await _update(context)

    assert result["status"] == "error"
    assert message in result["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_canvas_update_rejects_unreadable_undecryptable_or_deleted_targets(tmp_path: Path) -> None:
    """Missing, encrypted-but-undecryptable, and redacted canvases are not updated."""
    context = _context(tmp_path)
    context.client.room_get_event = AsyncMock(return_value=nio.RoomGetEventError(message="not found"))
    missing = await _update(context)
    _serve_event(context, _canvas_source(context), undecryptable=True)
    undecryptable = await _update(context)
    source = _canvas_source(context)
    source["unsigned"] = {"redacted_because": {"event_id": "$redaction"}}
    _serve_event(context, source)
    deleted = await _update(context)

    assert "could not be read" in missing["message"]
    assert "could not be read" in undecryptable["message"]
    assert "was deleted" in deleted["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_aimed_at_a_revision_names_the_canvas_id(tmp_path: Path) -> None:
    """Answers name both IDs; passing the revision tells the agent which ID to use instead."""
    context = _context(tmp_path)
    revision = {
        "type": "m.room.message",
        "event_id": "$canvas",
        "sender": context.client.user_id,
        "content": {
            "msgtype": "m.notice",
            "body": f"* {CANVAS_BODY}",
            "m.new_content": _canvas_source(context)["content"],
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
        },
    }
    _serve_event(context, revision)

    result = await _update(context)

    assert result["status"] == "error"
    assert "canvas_event_id='$original'" in result["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_over_limit_update_is_rejected_before_reading_the_target(tmp_path: Path) -> None:
    """A page that cannot be sent is refused without a Matrix round trip."""
    context = _context(tmp_path)
    context.client.room_get_event = AsyncMock()

    result = await _update(context, html="x" * (4 * 1024 * 1024 + 1))

    assert "limit" in result["message"]
    context.client.room_get_event.assert_not_awaited()
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_large_update_references_its_uploaded_page_from_the_edit(tmp_path: Path) -> None:
    """A new version of a large page is uploaded again and the edit carries the new reference."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context))
    _serve_upload(context, "mxc://example.org/v2")
    context.client.room_send.return_value = nio.RoomSendResponse("$edit", ROOM_ID)

    result = await _update(context, html="y" * 26_000)

    assert result["status"] == "ok"
    canvas = _sent_content(context)["m.new_content"]["io.mindroom.ui_action"]["canvas"]
    assert canvas["document"]["url"] == "mxc://example.org/v2"
    assert "html" not in canvas


@pytest.mark.asyncio
async def test_failed_canvas_update_is_reported(tmp_path: Path) -> None:
    """A failed edit is not reported as an updated canvas."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context))
    context.client.room_send.return_value = object()

    result = await _update(context)

    assert result["status"] == "error"
    assert result["message"] == "Failed to send the canvas update."


@pytest.mark.asyncio
async def test_team_context_cannot_show_a_canvas(tmp_path: Path) -> None:
    """Canvases keep the same single-agent identity rule as other UI requests."""
    context = _context(tmp_path, agent_name="research", include_team=True)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Plans", html="<p>1</p>"))

    assert result["status"] == "error"
    assert "configured agent" in result["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_large_canvas_in_an_encrypted_room_uploads_ciphertext(tmp_path: Path) -> None:
    """Encrypted rooms get an encrypted upload; the reference carries the key Chat needs to decrypt it."""
    context = _context(tmp_path)
    context.client.rooms[ROOM_ID].encrypted = True
    context.client.olm = MagicMock()
    _serve_upload(context, "mxc://example.org/enc")
    page = "x" * 26_000

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Big", html=page))

    assert result["status"] == "ok"
    upload = context.client.upload.await_args.kwargs
    assert upload["content_type"] == "application/octet-stream"
    assert upload["data_provider"](None, None).read() != page.encode("utf-8")
    document = _sent_content(context)["io.mindroom.ui_action"]["canvas"]["document"]
    assert document["mimetype"] == "text/html"
    assert document["size"] == 26_000
    assert "url" not in document
    assert document["file"]["url"] == "mxc://example.org/enc"
    assert document["file"]["v"] == "v2"
    assert document["file"]["key"]["k"]
    assert document["file"]["iv"]
    assert document["file"]["hashes"]["sha256"]


@pytest.mark.asyncio
async def test_large_canvas_is_not_uploaded_when_the_encrypted_room_refuses_sends(tmp_path: Path) -> None:
    """A send the room's trust policy would refuse leaves no orphan upload behind."""
    context = _context(tmp_path)
    context.client.rooms[ROOM_ID].encrypted = True
    context.client.olm = None
    _serve_upload(context)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Big", html="x" * 26_000))

    assert result["status"] == "error"
    assert "encrypted room" in result["message"]
    context.client.upload.assert_not_awaited()
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_canvas_rejects_html_that_is_not_unicode_text(tmp_path: Path) -> None:
    """A lone surrogate from a model cannot crash the tool."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Bad", html="<p>\ud800</p>"))

    assert result["message"] == "Canvas HTML must be valid Unicode text."


@pytest.mark.asyncio
async def test_canvas_file_over_the_limit_names_the_limit(tmp_path: Path) -> None:
    """The agent learns the limit, not only that the file was too big."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "big.html").write_bytes(b"x" * (4 * 1024 * 1024 + 1))
    context = _context(tmp_path)

    with tool_runtime_context(context):
        result = json.loads(
            await ChatUITools(tool_output_workspace_root=workspace).show_canvas(title="Big", path="big.html"),
        )

    assert result["message"] == "Canvas file is larger than the 4194304-byte limit."


@pytest.mark.asyncio
async def test_slides_from_a_file_update_in_place_after_an_edit(tmp_path: Path) -> None:
    """The live-development flow: edit the file, show it again with the canvas ID."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "deck.html").write_text("<section>Version 2</section>", encoding="utf-8")
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context))
    context.client.room_send.return_value = nio.RoomSendResponse("$edit", ROOM_ID)

    with tool_runtime_context(context):
        result = json.loads(
            await ChatUITools(tool_output_workspace_root=workspace).show_canvas(
                title="Deck",
                path="deck.html",
                canvas_event_id="$canvas",
            ),
        )

    assert result["revision_event_id"] == "$edit"
    canvas = _sent_content(context)["m.new_content"]["io.mindroom.ui_action"]["canvas"]
    assert canvas == {"title": "Deck", "html": "<section>Version 2</section>"}


@pytest.mark.asyncio
async def test_large_update_of_a_foreign_canvas_uploads_nothing(tmp_path: Path) -> None:
    """The target is checked before a large page is uploaded."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context), sender="@mindroom_other:example.org")
    context.client.upload = AsyncMock()

    result = await _update(context, html="y" * 26_000)

    assert "Only your own canvases" in result["message"]
    context.client.upload.assert_not_awaited()
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("uploaded", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"raw": False, "width": None},
        {"raw": True},
        {"width": 1440},
        {"raw": True, "width": 320},
        {"raw": True, "width": 2560},
        {"libraries": []},
        {"libraries": ["mermaid", "chartjs", "mermaid"]},
    ],
)
async def test_canvas_page_presentation_fields(tmp_path: Path, uploaded: bool, options: dict[str, object]) -> None:
    """Raw and viewport width live inside either page representation, not among authority fields."""
    context = _context(tmp_path)
    _serve_upload(context)
    page = "x" * 26_000 if uploaded else CANVAS_HTML

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Plans", html=page, **options))

    assert result["status"] == "ok"
    metadata = _sent_content(context)["io.mindroom.ui_action"]
    canvas = metadata["canvas"]
    expected: dict[str, object] = {"title": "Plans"}
    if options.get("raw"):
        expected["raw"] = True
    if options.get("width") is not None:
        expected["width"] = options["width"]
    if options.get("libraries"):
        expected["libraries"] = ["mermaid", "chartjs"]
    if uploaded:
        expected["document"] = {"mimetype": "text/html", "size": len(page), "url": "mxc://example.org/canvas"}
        context.client.upload.assert_awaited_once()
    else:
        expected["html"] = page
        context.client.upload.assert_not_awaited()
    assert canvas == expected
    assert {key: value for key, value in metadata.items() if key != "canvas"} == {
        "version": 1,
        "action": "show_canvas",
        "requester_id": REQUESTER_ID,
        "agent_user_id": context.client.user_id,
        "room_id": ROOM_ID,
        "thread_id": THREAD_ID,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [319, 2561, 1.5, True, "800"])
async def test_canvas_page_rejects_invalid_width_before_send_or_upload(tmp_path: Path, width: object) -> None:
    """Invalid viewports fail as tool payloads even for pages that would need an upload."""
    context = _context(tmp_path)
    _serve_upload(context)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Plans", html="x" * 26_000, width=width))

    assert result == {
        "tool": "chat_ui",
        "status": "error",
        "action": "show_canvas",
        "message": "Canvas width must be an integer from 320 to 2560 (not a boolean).",
    }
    context.client.room_send.assert_not_awaited()
    context.client.upload.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("libraries", [["plotly"], "chartjs", [1], ["d3", None]])
async def test_canvas_page_rejects_unknown_libraries_before_send_or_upload(tmp_path: Path, libraries: object) -> None:
    """Only the libraries Chat serves can be named, so a page never waits for one that cannot load."""
    context = _context(tmp_path)
    _serve_upload(context)

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Plans", html="x" * 26_000, libraries=libraries))

    assert result["status"] == "error"
    assert result["message"] == "Canvas libraries must be a list of: chartjs, d3, mermaid, katex."
    context.client.room_send.assert_not_awaited()
    context.client.upload.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("uploaded", [False, True])
@pytest.mark.parametrize("original_page_mode", [False, True])
@pytest.mark.parametrize(
    "options",
    [{}, {"raw": False, "width": None}, {"raw": True, "width": 390}, {"libraries": ["d3"]}],
)
async def test_canvas_page_update_presentation_is_revision_specific(
    tmp_path: Path,
    uploaded: bool,
    original_page_mode: bool,
    options: dict[str, object],
) -> None:
    """An update states presentation anew; inline and sharing retain their original authority."""
    context = _context(tmp_path)
    original = _canvas_source(
        context,
        inline=True,
        share_state=True,
        canvas={
            "title": "Plans",
            "html": "<p>1</p>",
            **({"raw": True, "width": 1440, "libraries": ["katex"]} if original_page_mode else {}),
        },
    )
    _serve_event(context, original)
    _serve_upload(context)
    page = "y" * 26_000 if uploaded else "<p>2</p>"

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(html=page, canvas_event_id="$canvas", **options))

    assert result["status"] == "ok"
    metadata = _sent_content(context)["m.new_content"]["io.mindroom.ui_action"]
    assert {key: value for key, value in metadata.items() if key != "canvas"} == {
        key: value for key, value in original["content"]["io.mindroom.ui_action"].items() if key != "canvas"
    }
    canvas = metadata["canvas"]
    assert canvas["title"] == "Plans"
    assert ("document" in canvas) is uploaded
    assert ("raw" in canvas) is bool(options.get("raw"))
    assert ("width" in canvas) is (options.get("width") is not None)
    assert canvas.get("libraries") == options.get("libraries")
    if options.get("raw"):
        assert canvas["raw"] is True
        assert canvas["width"] == 390


def _canvas_reply(journal_store: EventJournalStore) -> AbstractAsyncContextManager[SpanHandle]:
    return reply_span(
        journal_store.principal("researcher"),
        source_event_id="$request",
        room_id=ROOM_ID,
        thread_id=THREAD_ID,
        entity_name="researcher",
    )


@pytest.mark.asyncio
async def test_canvas_edit_size_probe_counts_original_authority_and_presentation(
    tmp_path: Path,
    journal_store: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The create decides inline HTML versus upload using the complete future edit envelope."""
    context = replace(_context(tmp_path), _matrix_reply_available=True)
    _serve_upload(context)
    probe = MagicMock(wraps=calculate_event_size)
    monkeypatch.setattr(chat_ui_module, "calculate_event_size", probe)
    show_page = partial(ChatUITools().show_canvas, title="Plans", inline=True, share_state=True, raw=True, width=1440)

    async with _canvas_reply(journal_store) as span:
        with tool_runtime_context(context):
            assert json.loads(await show_page(html="x"))["status"] == "ok"
            sample = probe.call_args.args[0]
            sent = _sent_content(context)["io.mindroom.ui_action"]
            assert sample["m.new_content"]["io.mindroom.ui_action"] == sent
            assert {key: sent[key] for key in ("inline", "share_state", "reply_id")} == {
                "inline": True,
                "share_state": True,
                "reply_id": span.reply_id,
            }
            assert sent["canvas"] == {"title": "Plans", "html": "x", "raw": True, "width": 1440}
            at_limit = "x" * (EDIT_MESSAGE_SIZE_LIMIT - calculate_event_size(sample) + 1)
            assert json.loads(await show_page(html=at_limit))["status"] == "ok"
            assert _sent_content(context)["io.mindroom.ui_action"]["canvas"]["html"] == at_limit
            context.client.upload.assert_not_awaited()
            over_limit = await show_page(html=at_limit + "x")

    assert json.loads(over_limit)["place"]
    assert "document" in _sent_content(context)["io.mindroom.ui_action"]["canvas"]
    context.client.upload.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("title", "label"),
    [("Énergie (2026)", "Canvas: Énergie (2026)"), ("[Click](https://other.example) <b>now</b>", "Canvas")],
)
async def test_bound_canvas_returns_a_safe_standalone_matrix_link(
    tmp_path: Path,
    journal_store: EventJournalStore,
    title: str,
    label: str,
) -> None:
    """The tool uses the resolved thread and encodes the returned event ID as one URL component."""
    context = _context(tmp_path, event_id="$id/with#reserved?ends(])%")
    context = replace(context, target=replace(context.target, source_thread_id=None), _matrix_reply_available=True)
    async with _canvas_reply(journal_store) as span:
        with tool_runtime_context(context):
            result = json.loads(await ChatUITools().show_canvas(title=title, html=CANVAS_HTML, inline=True))
        metadata = _sent_content(context)["io.mindroom.ui_action"]
        assert metadata["reply_id"] == span.reply_id
    href = "https://matrix.to/#/%21room%3Aexample.org/%24id%2Fwith%23reserved%3Fends%28%5D%29%25"
    assert result["place"] == f"[{label}]({href})"
    assert markdown_to_html(f"Before.\n\n{result['place']}\n\nAfter.").splitlines() == [
        "<p>Before.</p>",
        f'<p><a href="{href}">{label}</a></p>',
        "<p>After.</p>",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["detached", "other-room", "other-thread", "other-agent", "panel", "refused"])
async def test_canvas_places_only_successful_inline_creates_owned_by_the_reply(
    tmp_path: Path,
    journal_store: EventJournalStore,
    scenario: str,
) -> None:
    """Inherited scopes cannot bind an unrelated or detached UI action, and failures return no link."""
    context = _context(
        tmp_path,
        room_id="!other:example.org" if scenario == "other-room" else ROOM_ID,
        thread_id="$other" if scenario == "other-thread" else THREAD_ID,
        agent_name="general" if scenario == "other-agent" else "researcher",
    )
    context = replace(context, _matrix_reply_available=scenario != "detached")
    if scenario == "refused":
        context.client.room_send.return_value = nio.RoomSendError("refused", "M_FORBIDDEN")
    async with _canvas_reply(journal_store):
        with tool_runtime_context(context):
            result = json.loads(
                await ChatUITools().show_canvas(title="Plans", html=CANVAS_HTML, inline=scenario != "panel"),
            )
    assert "place" not in result
    assert result["status"] == ("error" if scenario == "refused" else "ok")
    if scenario != "refused":
        assert "reply_id" not in _sent_content(context)["io.mindroom.ui_action"]


@pytest.mark.asyncio
@pytest.mark.parametrize("inline", [None, False, True])
async def test_show_canvas_inline_marks_request(tmp_path: Path, inline: bool | None) -> None:
    """Only an explicitly inline new canvas asks Chat to show the page in the conversation."""
    context = replace(_context(tmp_path), _matrix_reply_available=True)
    options = {} if inline is None else {"inline": inline}

    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().show_canvas(title="Plans", html=CANVAS_HTML, **options))

    assert result["status"] == "ok"
    assert "place" not in result
    metadata = _sent_content(context)["io.mindroom.ui_action"]
    assert "reply_id" not in metadata
    if inline:
        assert metadata["inline"] is True
    else:
        assert "inline" not in metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("original_inline", [False, True])
@pytest.mark.parametrize("inline", [False, True])
async def test_show_canvas_update_keeps_original_inline(
    tmp_path: Path,
    journal_store: EventJournalStore,
    original_inline: bool,
    inline: bool,
) -> None:
    """An edit repeats the first request's display mode, regardless of the update's argument."""
    context = replace(_context(tmp_path), _matrix_reply_available=True)
    original = _canvas_source(context, **({"inline": True} if original_inline else {}))
    _serve_event(context, original)
    context.client.room_send.return_value = nio.RoomSendResponse("$edit", ROOM_ID)

    async with _canvas_reply(journal_store):
        with tool_runtime_context(context):
            result = json.loads(
                await ChatUITools().show_canvas(html="<p>2</p>", canvas_event_id="$canvas", inline=inline),
            )

    assert result["status"] == "ok"
    assert "place" not in result
    metadata = _sent_content(context)["m.new_content"]["io.mindroom.ui_action"]
    if original_inline:
        assert metadata["inline"] is True
    else:
        assert "inline" not in metadata
    assert {key: value for key, value in metadata.items() if key != "canvas"} == {
        key: value for key, value in original["content"]["io.mindroom.ui_action"].items() if key != "canvas"
    }


@pytest.mark.asyncio
async def test_a_canvas_that_shares_its_state_says_so_from_the_start(tmp_path: Path) -> None:
    """Sharing is an authority field of the request, so Chat can tell the user before anything is shared."""
    context = _context(tmp_path)

    with tool_runtime_context(context):
        await ChatUITools().show_canvas(title="Plans", html=CANVAS_HTML, share_state=True)

    assert _sent_content(context)["io.mindroom.ui_action"]["share_state"] is True


@pytest.mark.asyncio
async def test_updates_keep_a_canvas_sharing_and_cannot_start_it(tmp_path: Path) -> None:
    """An edit must repeat the original's sharing, and cannot turn sharing on behind the user's back."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context, share_state=True))
    context.client.room_send.return_value = nio.RoomSendResponse("$edit", ROOM_ID)
    await _update(context)
    assert _sent_content(context)["m.new_content"]["io.mindroom.ui_action"]["share_state"] is True

    unshared = _context(tmp_path)
    _serve_event(unshared, _canvas_source(unshared))
    with tool_runtime_context(unshared):
        result = json.loads(
            await ChatUITools().show_canvas(html="<p>2</p>", canvas_event_id="$canvas", share_state=True),
        )
    assert result["status"] == "error"
    assert "decided when a canvas is first shown" in result["message"]
    unshared.client.room_send.assert_not_awaited()


def _state_copy(
    *,
    sender: str = REQUESTER_ID,
    event_type: str = "io.mindroom.canvas_state",
    ts: int = 2_000,
    **content: object,
) -> nio.Event:
    return nio.Event.parse_event(
        {
            "type": event_type,
            "event_id": f"$copy-{ts}",
            "sender": sender,
            "origin_server_ts": ts,
            "content": {
                "version": 1,
                "m.relates_to": {"rel_type": "m.reference", "event_id": "$canvas"},
                **content,
            },
        },
    )


def _serve_relations(context: ToolRuntimeContext, *events: object) -> MagicMock:
    async def newest_first() -> AsyncIterator[object]:
        for event in events:
            yield event

    relations = MagicMock(side_effect=lambda *_args, **_kwargs: newest_first())
    context.client.room_get_event_relations = relations
    return relations


async def _read(context: ToolRuntimeContext, canvas_event_id: str = "$canvas") -> dict[str, object]:
    with tool_runtime_context(context):
        return json.loads(await ChatUITools(enable_show_canvas=True).read_canvas_state(canvas_event_id))


@pytest.mark.asyncio
async def test_reading_a_canvas_state_returns_the_requesters_newest_copy(tmp_path: Path) -> None:
    """Copies from anyone else, and other references to the canvas, are skipped."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context, share_state=True))
    relations = _serve_relations(
        context,
        _state_copy(sender="@mallory:example.org", ts=4_000, json='{"done":["forged"]}'),
        _state_copy(event_type="m.room.message", ts=3_500, msgtype="m.text", body="a reply"),
        _state_copy(ts=3_000, json='{"done":["tent"]}', inputs='{"#rate":"7"}'),
        _state_copy(ts=2_000, json='{"done":[]}'),
    )

    result = await _read(context)

    assert result["status"] == "ok"
    assert result["state"] == {"done": ["tent"]}
    assert result["inputs"] == {"#rate": "7"}
    assert result["shared_at"] == "1970-01-01T00:00:03+00:00"
    assert relations.call_args.args[:3] == (ROOM_ID, "$canvas", RelationshipType.reference)
    assert relations.call_args.kwargs["direction"] == nio.MessageDirection.back


@pytest.mark.asyncio
async def test_reading_a_canvas_state_decrypts_copies_in_encrypted_rooms(tmp_path: Path) -> None:
    """The server sees only m.room.encrypted, so the type is checked after decrypting."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context, share_state=True))
    encrypted = MagicMock(spec=nio.MegolmEvent)
    encrypted.sender = REQUESTER_ID
    encrypted.server_timestamp = 5_000
    _serve_relations(context, encrypted)
    context.client.olm = MagicMock()
    context.client.decrypt_event = MagicMock(return_value=_state_copy(json='{"done":["map"]}'))

    result = await _read(context)

    assert result["state"] == {"done": ["map"]}
    context.client.decrypt_event.assert_called_once_with(encrypted)


@pytest.mark.asyncio
async def test_reading_a_large_canvas_state_follows_its_sidecar(tmp_path: Path) -> None:
    """State too large for one event arrives as a long-text sidecar, and its fields are read from the download."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context, share_state=True))
    _serve_relations(
        context,
        _state_copy(
            msgtype="m.file",
            url="mxc://example.org/state",
            **{"io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"}},
        ),
    )
    payload = {"version": 1, "json": '{"notes":"long"}', "inputs": '{"#rate":"7"}'}
    context.client.download = AsyncMock(
        return_value=MagicMock(spec=nio.DownloadResponse, body=json.dumps(payload).encode()),
    )

    result = await _read(context)

    assert (result["state"], result["inputs"]) == ({"notes": "long"}, {"#rate": "7"})
    context.client.download.assert_awaited_once()


@pytest.mark.asyncio
async def test_reading_a_canvas_state_reports_nothing_shared_and_unshared_canvases(tmp_path: Path) -> None:
    """The agent learns why there is no state, and only its own shared canvases can be read."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context, share_state=True))
    _serve_relations(context)
    nothing = await _read(context)
    assert nothing["status"] == "ok"
    assert "Nothing shared yet" in nothing["message"]

    unshared = _context(tmp_path)
    _serve_event(unshared, _canvas_source(unshared))
    result = await _read(unshared)
    assert result["status"] == "error"
    assert "does not share its state" in result["message"]

    foreign = _context(tmp_path)
    _serve_event(foreign, _canvas_source(foreign, share_state=True), sender="@mindroom_other:example.org")
    result = await _read(foreign)
    assert result["action"] == "read_canvas_state"
    assert "Only your own canvases can be read." in result["message"]

    not_an_event = await _read(context, "canvas")
    assert not_an_event["status"] == "error"
    assert "earlier show_canvas call" in not_an_event["message"]


@pytest.mark.asyncio
async def test_an_unreadable_newest_copy_is_reported_never_replaced_by_an_older_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agent acting on superseded choices is worse than one told to try again."""
    older = _state_copy(ts=1_000, json='{"done":[]}')

    undecryptable = _context(tmp_path)
    _serve_event(undecryptable, _canvas_source(undecryptable, share_state=True))
    encrypted = MagicMock(spec=nio.MegolmEvent)
    encrypted.sender = REQUESTER_ID
    _serve_relations(undecryptable, encrypted, older)
    undecryptable.client.olm = MagicMock()
    undecryptable.client.decrypt_event = MagicMock(side_effect=nio.EncryptionError("no key"))
    result = await _read(undecryptable)
    assert result["status"] == "error"
    assert "could not be decrypted" in result["message"]

    # A deleted copy is gone (servers drop it from the relations), so the one before it is current.
    deleted = _context(tmp_path)
    _serve_event(deleted, _canvas_source(deleted, share_state=True))
    redacted = MagicMock(spec=nio.RedactedEvent)
    redacted.sender = REQUESTER_ID
    _serve_relations(deleted, redacted, older)
    assert (await _read(deleted))["state"] == {"done": []}

    unread = _context(tmp_path)
    _serve_event(unread, _canvas_source(unread, share_state=True))
    _serve_relations(unread, _state_copy(ts=3_000, msgtype="m.file", url="mxc://example.org/state"), older)

    async def download_failed(source: dict[str, object], _client: object) -> dict[str, object]:
        return {**source, "content": {"msgtype": "m.file", "url": "mxc://example.org/state"}}

    monkeypatch.setattr("mindroom.custom_tools.chat_ui.resolve_event_source_content", download_failed)
    assert "could not be read" in (await _read(unread))["message"]


@pytest.mark.asyncio
async def test_a_copy_buried_under_other_references_is_not_reported_as_nothing_shared(tmp_path: Path) -> None:
    """Other members' references to the canvas cannot make the user's choices look absent."""
    context = _context(tmp_path)
    _serve_event(context, _canvas_source(context, share_state=True))
    noise = [_state_copy(sender="@mallory:example.org", ts=10_000 + index) for index in range(50)]
    _serve_relations(context, *noise, _state_copy(json='{"done":["tent"]}'))

    result = await _read(context)

    assert result["status"] == "error"
    assert "not among the newest references" in result["message"]


@pytest.mark.asyncio
async def test_find_ui_returns_room_bound_markdown_without_sending(tmp_path: Path) -> None:
    """The agent can copy a link into an ordinary reply instead of sending an active notice."""
    context = _context(tmp_path)
    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().find_ui("members", kind="room_panel", limit=1))
    assert result["status"] == "ok"
    (match,) = result["results"]
    assert match["markdown"] == (
        f"[{match['title']}](mindroom://ui/room/panel/members?room=%21room%3Aexample.org&thread=%24root)"
    )
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_canvas_panel_is_discoverable_but_cannot_be_opened_by_open_ui(tmp_path: Path) -> None:
    """The default toolkit offers a copyable link, not an alternate way to auto-open Canvas."""
    context = _context(tmp_path)
    toolkit = ChatUITools()
    with tool_runtime_context(context):
        found = json.loads(await toolkit.find_ui("room/panel/canvas", limit=1))
        denied = json.loads(await toolkit.open_ui("room/panel/canvas"))
    assert found["status"] == "ok"
    (match,) = found["results"]
    assert match["destination"] == "room/panel/canvas"
    assert match["auto_openable"] is False
    assert match["markdown"] == (
        f"[{match['title']}](mindroom://ui/room/panel/canvas?room=%21room%3Aexample.org&thread=%24root)"
    )
    assert denied["status"] == "error"
    assert "can only be opened with a link" in denied["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("destination", "params", "wire_fields"),
    [
        ("settings/notifications", None, {"action": "open_settings", "section": "notifications"}),
        ("settings", None, {"action": "open_settings", "section": "general"}),
        ("settings/appearance", None, {"action": "open_settings", "section": "general"}),
        ("settings/general", None, {"action": "open_settings", "section": "general"}),
        ("settings/privacy", None, {"action": "open_settings", "section": "devices"}),
        ("settings/devices", None, {"action": "open_settings", "section": "devices"}),
        ("settings/chats", None, {"action": "open_settings", "section": "emojis-stickers"}),
        ("settings/emojis-stickers", None, {"action": "open_settings", "section": "emojis-stickers"}),
        ("settings/developer-tools", None, {"action": "open_settings", "section": "developer"}),
        ("settings/developer", None, {"action": "open_settings", "section": "developer"}),
        ("settings/mindroom", None, {"action": "open_destination", "destination": "settings/mindroom"}),
        ("settings/computers", None, {"action": "open_destination", "destination": "settings/mindroom"}),
        ("room/panel/members", {"room": ROOM_ID, "thread": THREAD_ID}, {"action": "open_panel", "panel": "members"}),
        *(
            (
                destination,
                {"setting": "messageSpacing"},
                {
                    "action": "open_destination",
                    "destination": "settings/appearance",
                    "params": {"setting": "messageSpacing"},
                },
            )
            for destination in ("settings", "settings/appearance")
        ),
        (
            "room/panel/plugin/acme/inspector",
            {"room": ROOM_ID, "thread": THREAD_ID},
            {"action": "open_destination", "destination": "room/panel/plugin/acme/inspector"},
        ),
    ],
)
async def test_open_ui_emits_only_the_validated_destination(
    tmp_path: Path,
    destination: str,
    params: dict[str, str] | None,
    wire_fields: dict[str, object],
) -> None:
    """Both new and legacy-compatible opens are one ordinary, requester-bound notice."""
    context = _context(tmp_path)
    with tool_runtime_context(context):
        result = json.loads(await ChatUITools().open_ui(destination, params))
    assert result["status"] == "ok"
    assert result["event_id"] == "$ui-action"
    content = _sent_content(context)
    assert content["msgtype"] == "m.notice"
    assert "in MindRoom Chat" in content["body"]
    assert content["io.mindroom.ui_action"] == {
        "version": 1,
        "requester_id": REQUESTER_ID,
        "agent_user_id": context.client.user_id,
        "room_id": ROOM_ID,
        "thread_id": THREAD_ID,
        **wire_fields,
    }


@pytest.mark.asyncio
async def test_open_ui_cannot_redirect_the_notice_room_thread_or_computer(tmp_path: Path) -> None:
    """A valid destination does not allow the model to replace any trusted routing field."""
    context = _context(tmp_path)
    toolkit = ChatUITools()
    with tool_runtime_context(context):
        for params, message in (
            ({"room": "!elsewhere:example.org"}, "Destination must use the current room."),
            ({"thread": "$other"}, "Destination must use the current thread."),
            ({"agent": "@other:example.org"}, "Only this agent's Computer panel can be opened."),
            ({"agent": "general"}, "Only this agent's Computer panel can be opened."),
        ):
            result = json.loads(await toolkit.open_ui("room/panel/computer", params))
            assert result["status"] == "error"
            assert result["message"] == message
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_ref", ["short_name", "matrix_id"])
async def test_open_ui_sends_a_computer_notice_for_either_self_identifier(
    tmp_path: Path,
    agent_ref: Literal["short_name", "matrix_id"],
) -> None:
    """Both self identifiers send the same sender-bound notice on the first request."""
    context = replace(_context(tmp_path), correlation_id="$turn")
    agent = context.agent_name if agent_ref == "short_name" else context.client.user_id
    toolkit = ChatUITools()
    with tool_runtime_context(context):
        result = json.loads(await toolkit.open_ui("room/panel/computer", {"agent": agent}))
        assert result["status"] == "ok"
        assert result["event_id"] == "$ui-action"
        context.client.room_send.assert_awaited_once()
        assert _sent_content(context)["io.mindroom.ui_action"] == _show_computer_metadata(context, THREAD_ID)
        await toolkit.open_panel("computer")
    context.client.room_send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("filter_name", ["include_tools", "exclude_tools"])
async def test_configured_panel_filters_cannot_be_bypassed(tmp_path: Path, filter_name: str) -> None:
    """Explicit panel exclusions cover plugins, but an include-only legacy tool does not restore open_ui."""
    context = _context(tmp_path)
    toolkit = _configured_chat_ui(context, {filter_name: ["open_panel"]})
    if filter_name == "include_tools":
        assert toolkit_function_names(toolkit) == ("open_panel",)
        return
    with tool_runtime_context(context):
        for destination in ("room/panel/members", "room/panel/computer", "room/panel/plugin/acme/inspector"):
            assert json.loads(await toolkit.open_ui(destination))["status"] == "error"
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicitly_including_only_open_ui_allows_legacy_destinations(tmp_path: Path) -> None:
    """Opting in to open_ui is sufficient unless the operator explicitly excludes a destination family."""
    context = _context(tmp_path)
    toolkit = _configured_chat_ui(context, {"include_tools": ["open_ui"]})
    assert toolkit_function_names(toolkit) == ("open_ui",)
    with tool_runtime_context(context):
        assert json.loads(await toolkit.open_ui("settings/notifications"))["status"] == "ok"
        assert json.loads(await toolkit.open_ui("room/panel/members"))["status"] == "ok"
