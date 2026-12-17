"""Tests for the native matrix_message tool."""

from __future__ import annotations

import asyncio
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import nio
import pytest
from pydantic import ValidationError

import mindroom.tools  # noqa: F401
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.attachments.storage import load_attachment, register_local_attachment
from mindroom.bot_runtime_view import BotRuntimeState
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.matrix import MindRoomUserConfig
from mindroom.constants import (
    ACTING_REQUESTER_KEY,
    AGENT_AUTHORED_KEY,
    ATTACHMENT_IDS_KEY,
    AUTOMATION_ORIGIN_KEY,
    FORK_CONTENT_KEY,
    HOOK_SOURCE_KEY,
    ORIGINAL_SENDER_KEY,
    SKIP_MENTIONS_KEY,
    SOURCE_KIND_KEY,
    TURN_RESTRICTIONS_KEY,
    VISIBLE_ROUTER_VOICE_ECHO_KEY,
)
from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.custom_tools.matrix_agent_discovery import _MatrixRoomAgent
from mindroom.custom_tools.matrix_conversation_operations import MatrixMessageOperationResult
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.subagent_parent import SubagentParentTools
from mindroom.delegation.lifecycle import child_run_context, start_child_turn
from mindroom.dispatch_source import (
    EXTERNAL_TRIGGER_SOURCE_KIND,
    HOOK_SOURCE_KIND,
    SCHEDULED_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
)
from mindroom.execution_preparation import _without_untrusted_authorship_claims
from mindroom.history.conversation_text import utterances
from mindroom.ingress_validation import IngressValidator, IngressValidatorDeps
from mindroom.interactive import parse_and_format_interactive
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.matrix.client_delivery import build_edit_event_content
from mindroom.matrix.client_visible_messages import trusted_visible_sender_ids
from mindroom.matrix.conversation_hydration import HYDRATED_PROMPT_WINDOW_MESSAGES
from mindroom.matrix.event_types import VISIBLE_MESSAGE_EVENT_TYPES
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.message_builder import build_thread_relation
from mindroom.matrix.provenance import TurnOutput, stamped
from mindroom.matrix.state import MatrixState
from mindroom.matrix.thread_history_result import ThreadHistoryResult, thread_history_result
from mindroom.matrix_content_keys import (
    ROUTE_EVENT_TYPE,
    STREAM_VISIBLE_BODY_KEY,
    SUPPRESS_PUSH_KEY,
    THREAD_SUMMARY_CONTENT_KEY,
)
from mindroom.message_target import MessageTarget
from mindroom.response_runner import _turn_run_metadata
from mindroom.run_metadata_keys import RECALL_SOURCES_RUN_METADATA_KEY
from mindroom.session_ids import create_session_id
from mindroom.session_storage.store import LoggedRun
from mindroom.teams.members import _as_member
from mindroom.thread_summary import automatic as thread_summary_automatic
from mindroom.tool_system.events import ToolTraceEntry, build_tool_trace_content
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.agent_tool_helpers import toolkit_offers
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.identity_helpers import entity_ids
from tests.matrix_state_helpers import make_room_get_state_mock, save_matrix_state
from tests.response_runner_helpers import _plain_request, _target
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.support.composable_graph_memory import episode_text
from tests.support.delivery import (
    delivered_matrix_event,
    delivered_matrix_side_effect,
    event_serving_client,
    make_latest_thread_event_id_mock,
    make_thread_reply_lookup,
    patch_send_file_outcome,
    serve_conversation_reader,
)
from tests.support.turn_mocks import make_visible_message
from tests.support.turn_preparation import build_unseen_context_messages_for_test
from tests.test_background_delegation import _prepared_child
from tests.tool_position_helpers import _case, _sent, _wire

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.config.models import FileAccess
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.matrix.client_delivery import DeliveredMatrixEvent
    from mindroom.thread_summary.schedule import _ThreadSummaryBaselines


_DEFAULT_RESOLVED_THREAD_ID = object()


@pytest.fixture(autouse=True)
def _reset_matrix_message_rate_limit() -> None:
    MatrixMessageTools._recent_actions.clear()


async def _empty_async_iterator() -> AsyncIterator[object]:
    if False:
        yield None


def _make_context(
    *,
    room_id: str = "!room:localhost",
    thread_id: str | None = "$thread:localhost",
    requester_id: str = "@user:localhost",
    bot_accounts: list[str] | None = None,
    mindroom_user: MindRoomUserConfig | None = None,
    resolved_thread_id: object = _DEFAULT_RESOLVED_THREAD_ID,
    storage_path: Path | None = None,
    attachment_ids: tuple[str, ...] = (),
    agent_thread_mode: str = "thread",
    client_user_id: str = "@mindroom_general:localhost",
) -> ToolRuntimeContext:
    runtime_root = storage_path or Path(tempfile.mkdtemp())
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General Agent",
                    thread_mode=agent_thread_mode,
                ),
            },
            bot_accounts=bot_accounts or [],
            mindroom_user=mindroom_user,
        ),
        test_runtime_paths(runtime_root),
    )
    client = make_matrix_client_mock(user_id=client_user_id)
    room = nio.MatrixRoom(room_id, client.user_id)
    room.add_member(client.user_id, "General Agent", None)
    room.members_synced = True
    client.rooms = {room_id: room}
    client.room_send = AsyncMock()
    client.room_messages = AsyncMock()
    client.room_get_event_relations = MagicMock(
        side_effect=lambda *_args, **_kwargs: _empty_async_iterator(),
    )
    conversation_reader = make_conversation_reader_mock()
    conversation_reader.latest_thread_event_id = make_latest_thread_event_id_mock()
    membership = MagicMock()
    membership.membership_epoch = AsyncMock(return_value=0)
    membership.interactive_prompt_is_current = AsyncMock(return_value=True)
    return make_test_tool_runtime_context(
        agent_name="general",
        target=MessageTarget(
            room_id=room_id,
            source_thread_id=thread_id,
            resolved_thread_id=thread_id if resolved_thread_id is _DEFAULT_RESOLVED_THREAD_ID else resolved_thread_id,
            reply_to_event_id="$reply:localhost",
            session_id=create_session_id(
                room_id,
                thread_id if resolved_thread_id is _DEFAULT_RESOLVED_THREAD_ID else resolved_thread_id,
            ),
        ),
        requester_id=requester_id,
        client=client,
        config=config,
        runtime_paths=runtime_paths_for(config),
        relations=make_relation_lookup(),
        conversation_reader=conversation_reader,
        room=None,
        storage_path=storage_path,
        attachment_ids=attachment_ids,
        membership=membership,
    )


def test_matrix_message_tool_registered_and_instantiates() -> None:
    """Matrix message tool should be available from metadata registry."""
    config = bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General Agent")}),
        test_runtime_paths(Path(tempfile.mkdtemp())),
    )
    assert "matrix_message" in builtin_tool_registry()
    assert isinstance(
        get_tool_by_name(
            "matrix_message",
            runtime_paths_for(config),
            worker_target=None,
            tools=builtin_tool_registry(),
        ),
        MatrixMessageTools,
    )


@pytest.mark.asyncio
async def test_matrix_message_requires_runtime_context() -> None:
    """Tool should fail clearly when called without Matrix runtime context."""
    payload = json.loads(await MatrixMessageTools().matrix_message(action="send", message="hello"))
    assert payload["status"] == "error"
    assert payload["tool"] == "matrix_message"
    assert "context" in payload["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("current_thread", "requested_thread"),
    [
        pytest.param("$thread", None, id="inherited-thread"),
        pytest.param("$thread", "$thread", id="explicit-thread"),
        pytest.param("$thread", "$reply", id="resolved-thread"),
        pytest.param(None, None, id="inherited-timeline"),
        pytest.param(None, "room", id="explicit-timeline"),
    ],
)
async def test_plain_send_to_current_conversation_belongs_in_normal_reply(
    current_thread: str | None,
    requested_thread: str | None,
) -> None:
    """Use the resolved conversation, not only the caller's literal arguments."""
    ctx = replace(
        _make_context(thread_id=current_thread, agent_thread_mode="thread" if current_thread else "room"),
        _matrix_reply_available=True,
    )
    if requested_thread == "$reply":
        ctx = replace(ctx, relations=make_thread_reply_lookup("$reply", "$thread"))
    with tool_runtime_context(ctx):
        payload = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="hello", thread_id=requested_thread),
        )

    assert payload["status"] == "error"
    assert "write the message directly in your normal response" in payload["message"].lower()
    ctx.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_send_defaults_to_current_conversation() -> None:
    """A recipientless send inherits its target and stays restricted for room watchers."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id="$ctx-thread:localhost")
    ctx = replace(ctx, turn_restrictions=TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY})))

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_message(action="send", message="hello"))

    assert payload["status"] == "ok"
    assert payload["action"] == "send"
    assert payload["thread_id"] == "$ctx-thread:localhost"
    sent_content = stamped(mock_send.await_args.args[2], mock_send.await_args.kwargs["provenance"])
    assert sent_content["body"] == "hello"
    assert sent_content["m.relates_to"]["event_id"] == "$ctx-thread:localhost"
    assert sent_content[SKIP_MENTIONS_KEY] is True
    assert ORIGINAL_SENDER_KEY not in sent_content
    assert SOURCE_KIND_KEY not in sent_content
    assert sent_content[TURN_RESTRICTIONS_KEY] == {"denied": [SLACK_WRITE_CAPABILITY]}


@pytest.mark.asyncio
async def test_matrix_message_active_mentions_mark_trusted_human_relay() -> None:
    """Intentional mention dispatch preserves its requester and denials, but not a PR exception."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None)
    scope = GitHubPRScope("github", ctx.requester_id, ctx.agent_name, ctx.room_id, "$root", "1" * 64)
    ctx = replace(ctx, turn_restrictions=TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope))

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="@general continue work",
                recipient="general",
            ),
        )

    assert payload["status"] == "ok"
    sent_content = stamped(mock_send.await_args.args[2], mock_send.await_args.kwargs["provenance"])
    assert sent_content["m.mentions"] == {"user_ids": [ctx.client.user_id]}
    assert SKIP_MENTIONS_KEY not in sent_content
    assert sent_content[ORIGINAL_SENDER_KEY] == ctx.requester_id
    assert sent_content[SOURCE_KIND_KEY] == TRUSTED_INTERNAL_RELAY_SOURCE_KIND
    assert sent_content[TURN_RESTRICTIONS_KEY] == {"denied": [AUTOMATION_WRITE_CAPABILITY]}


@pytest.mark.parametrize(
    ("path", "recalled", "kept"),
    [
        ("current", True, False),
        ("history", True, False),
        ("own-history", False, False),
        ("history", False, True),
        ("router", True, True),
        ("voice-history", True, True),
        ("marked-voice-history", True, False),
        ("masquerade-history", True, False),
        ("masquerade-history", False, True),
        ("voice-current", True, True),
        ("moved-history", True, False),
        ("moved-history", False, True),
        ("external-history", True, True),
    ],
)
@pytest.mark.asyncio
async def test_graph_does_not_attribute_agent_tool_relay_to_requester(
    tmp_path: Path,
    path: str,
    *,
    recalled: bool,
    kept: bool,
) -> None:
    """Check the authored evidence of the actual tool event in both recipient and later history."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None, storage_path=tmp_path)
    ctx.config.agents["recipient"] = AgentConfig(display_name="Recipient")
    identities = entity_ids(ctx.config, ctx.runtime_paths)
    sender = identities["general"].full_id
    recipient = identities["recipient"].full_id
    ctx.client.rooms[ctx.room_id].add_member(recipient, "Recipient", None)
    body = "The observatory crew found a spare lens."
    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$relay")),
        ) as mock_send,
        tool_runtime_context(ctx),
    ):
        response = json.loads(await tool.matrix_message(action="send", message=body, recipient="recipient"))
    assert response["status"] == "ok", response
    content = stamped(mock_send.await_args.args[2], mock_send.await_args.kwargs["provenance"])
    validator = IngressValidator(
        IngressValidatorDeps(
            runtime=BotRuntimeState(orchestrator=ready_runtime(ctx.config, ctx.runtime_paths)),
            runtime_paths=ctx.runtime_paths,
            agent_name="recipient",
            matrix_id=identities["recipient"],
            turn_store=MagicMock(),
            turn_policy=MagicMock(),
            settle_ignored_sources=AsyncMock(),
        ),
    )
    routed = path == "router"
    carried = path.endswith("history")
    if path in {"voice-history", "marked-voice-history"}:
        content[VISIBLE_ROUTER_VOICE_ECHO_KEY] = True
    if path == "marked-voice-history":
        content[AGENT_AUTHORED_KEY] = sender
    if path == "moved-history":
        content.pop(SOURCE_KIND_KEY)
    if path == "masquerade-history":
        content = {"body": body, "msgtype": "m.text", AGENT_AUTHORED_KEY: sender}
    if path == "voice-current":
        content[SOURCE_KIND_KEY] = "voice"
    source = {"content": content, **({ROUTE_EVENT_TYPE: ["$human"]} if routed else {})}
    facts = validator.classify_source(sender, source, room_id=ctx.room_id)
    if not carried:
        assert facts.run_requester_id == ctx.requester_id
    visible_sender = ctx.requester_id if path in {"external-history", "masquerade-history"} else sender
    visible = make_visible_message(sender=visible_sender, body=content["body"], content=content, event_id="$relay")
    history = _without_untrusted_authorship_claims([visible] if carried else [], ctx.config, ctx.runtime_paths)
    prepared, _ = build_unseen_context_messages_for_test(
        "Where is it?" if carried else content["body"],
        history or (),
        seen_event_ids=set(),
        current_event_id="$next" if carried else "$relay",
        active_event_ids=(),
        response_sender_id=sender if path == "own-history" else recipient,
        current_sender_id=ctx.requester_id if carried else facts.origin.speaker_id,
        config=ctx.config,
    )
    request = _plain_request(_target())
    if not carried:
        request = replace(
            request,
            response_envelope=replace(request.response_envelope, origin=facts.origin),
            prompt_source_event_ids=("$human",) if routed else (),
        )
    run = RunRecord(
        run_id="relay-evidence",
        agent_id="recipient",
        messages=list(prepared.in_request_order()),
        user_id=ctx.requester_id,
        status=RunStatus.completed,
        metadata={
            **_turn_run_metadata(request),
            RECALL_SOURCES_RUN_METADATA_KEY: ["knowledge_graph"] if recalled else [],
        },
    )
    stored = RunRecord.from_dict(run.to_dict())
    assert any(body in line.unredacted for line in utterances(stored))
    evidence = episode_text(ctx.config, [LoggedRun(1, stored)], "conversation", agent_name="recipient")
    assert (body in evidence) is kept, evidence
    if carried:
        assert "Where is it?" in evidence


@pytest.mark.asyncio
async def test_matrix_message_active_mentions_do_not_promote_managed_requester() -> None:
    """Intentional mention dispatch should not classify managed requesters as humans."""
    tool = MatrixMessageTools()
    ctx = _make_context(
        thread_id=None,
        requester_id="@mindroom_router:localhost",
    )

    ctx.config.agents["code"] = AgentConfig(display_name="Code")
    entity_ids(ctx.config, ctx.runtime_paths)
    ctx.client.rooms[ctx.room_id].add_member("@mindroom_code:localhost", "Code", None)
    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="@general continue work",
                recipient="code",
            ),
        )

    assert payload["status"] == "ok"
    sent_content = mock_send.await_args.args[2]
    assert sent_content["m.mentions"] == {"user_ids": ["@mindroom_code:localhost"]}
    assert SKIP_MENTIONS_KEY not in sent_content
    assert ORIGINAL_SENDER_KEY not in sent_content
    assert SOURCE_KIND_KEY not in sent_content


@pytest.mark.parametrize(
    ("requester_id", "bot_accounts", "mindroom_user", "acting_requester"),
    [
        ("@bridge_bot:localhost", ["@bridge_bot:localhost"], None, "@bridge_bot:localhost"),
        ("@mindroom_user:localhost", [], MindRoomUserConfig(), None),
    ],
)
@pytest.mark.asyncio
async def test_matrix_message_active_mentions_do_not_promote_non_human_requester(
    requester_id: str,
    bot_accounts: list[str],
    mindroom_user: MindRoomUserConfig | None,
    acting_requester: str | None,
) -> None:
    """Trusted relay provenance requires a human; the recipient still acts for a configured bot account."""
    tool = MatrixMessageTools()
    ctx = _make_context(
        thread_id=None,
        requester_id=requester_id,
        bot_accounts=bot_accounts,
        mindroom_user=mindroom_user,
    )

    ctx.config.agents["code"] = AgentConfig(display_name="Code")
    entity_ids(ctx.config, ctx.runtime_paths)
    ctx.client.rooms[ctx.room_id].add_member("@mindroom_code:localhost", "Code", None)
    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="@general continue work",
                recipient="code",
            ),
        )

    assert payload["status"] == "ok"
    sent_content = stamped(mock_send.await_args.args[2], mock_send.await_args.kwargs["provenance"])
    assert sent_content["m.mentions"] == {"user_ids": ["@mindroom_code:localhost"]}
    assert SKIP_MENTIONS_KEY not in sent_content
    assert ORIGINAL_SENDER_KEY not in sent_content
    assert SOURCE_KIND_KEY not in sent_content
    assert sent_content.get(ACTING_REQUESTER_KEY) == acting_requester


@pytest.mark.asyncio
async def test_matrix_message_send_resolves_room_alias_before_send(tmp_path: Path) -> None:
    """Explicit room aliases should resolve to room IDs before authorization and delivery."""
    tool = MatrixMessageTools()
    ctx = _make_context(storage_path=tmp_path, thread_id=None)
    state = MatrixState()
    state.add_room("ops", room_id="!ops:localhost", alias="#ops:localhost", name="Ops")
    save_matrix_state(state, ctx.runtime_paths)

    with (
        patch("mindroom.custom_tools.matrix_message.room_access_allowed", return_value=True) as mock_access,
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_message(action="send", message="hello", room_id="#ops:localhost"))

    # MindRoom's record of its own room wins, because any account may repoint the alias in the directory.
    ctx.client.room_resolve_alias.assert_not_awaited()
    mock_access.assert_called_once_with(ctx, "!ops:localhost", contact_room_ok=True)
    assert mock_send.await_args.args[1] == "!ops:localhost"
    assert payload["status"] == "ok"
    assert payload["room_id"] == "!ops:localhost"


@pytest.mark.asyncio
async def test_matrix_message_send_resolves_a_room_alias_through_the_directory() -> None:
    """An alias of a room MindRoom did not create resolves through Matrix before authorization and delivery."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None)
    ctx.client.room_resolve_alias = AsyncMock(
        return_value=nio.RoomResolveAliasResponse(
            room_alias="#ideas:example.org",
            room_id="!ideas:localhost",
            servers=[],
        ),
    )

    with (
        patch("mindroom.custom_tools.matrix_message.room_access_allowed", return_value=True) as mock_access,
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_message(action="send", message="hello", room_id="#ideas:example.org"))

    mock_access.assert_called_once_with(ctx, "!ideas:localhost", contact_room_ok=True)
    assert mock_send.await_args.args[1] == "!ideas:localhost"
    assert payload["status"] == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("room_id", ["Ops Room", "#gone:example.org"])
async def test_matrix_message_unknown_room_is_reported_as_unknown(room_id: str) -> None:
    """A room name or alias that names no room is unknown, not an access denial."""
    tool = MatrixMessageTools()
    ctx = _make_context()
    ctx.client.room_resolve_alias = AsyncMock(
        return_value=nio.RoomResolveAliasError(message="Room alias not found", status_code="M_NOT_FOUND"),
    )

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="send", message="hello", room_id=room_id))

    assert payload["status"] == "error"
    assert payload["message"] == f"Unknown room {room_id!r}; pass a room ID, alias, or configured room name."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {"message": "hello"},
        {"action": "delete", "message": "hello"},
        {"action": "send", "message": "hello", "room_id": 123},
        {"action": "send", "message": "hello", "new_thread": "maybe"},
        {"action": "send", "attachments": "att_context_file"},
        {"action": "send", "message": "hello", "idempotency_key": 7},
    ],
)
async def test_matrix_message_rejects_malformed_arguments(kwargs: dict[str, object]) -> None:
    """Arguments that disagree with the signature fail call validation before the tool body runs."""
    entrypoint = toolkit_offers(MatrixMessageTools(), "matrix_message").entrypoint
    ctx = _make_context()

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new_callable=AsyncMock,
        ) as mock_send,
        tool_runtime_context(ctx),
        pytest.raises(ValidationError),
    ):
        await entrypoint(**kwargs)

    mock_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    [
        ({"action": "send", "recipient": "  "}, "recipient must be a non-empty string when provided."),
        ({"action": "send", "thread_id": ""}, "thread_id must be a non-empty string when provided."),
        ({"action": "edit", "event_id": " "}, "event_id must be a non-empty string when provided."),
    ],
)
async def test_matrix_message_rejects_blank_values(kwargs: dict[str, object], expected_message: str) -> None:
    """Blank identifiers return a tool error before anything is sent."""
    tool = MatrixMessageTools()
    ctx = _make_context()

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new_callable=AsyncMock,
        ) as mock_send,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_message(**{"message": "hello", **kwargs}))

    assert payload["status"] == "error"
    assert expected_message in payload["message"]
    mock_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_strips_targets_and_drops_blank_attachments() -> None:
    """Thread IDs and attachment references are stripped, and blank attachment entries are dropped."""
    tool = MatrixMessageTools()
    ctx = _make_context()
    dispatch = AsyncMock(return_value=MatrixMessageOperationResult(status="ok", fields={}))

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.MatrixMessageOperations.dispatch_action",
            new=dispatch,
        ),
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                thread_id=" $other-thread ",
                attachments=[" att_first ", "   ", "./att_second"],
            ),
        )

    assert payload["status"] == "ok"
    assert dispatch.await_args.kwargs["thread_id"] == "$other-thread"
    assert dispatch.await_args.kwargs["attachments"] == ["att_first", "./att_second"]


@pytest.mark.asyncio
async def test_matrix_message_send_room_sentinel_stays_room_level() -> None:
    """thread_id='room' should disable thread metadata for sends."""
    tool = MatrixMessageTools()
    ctx = replace(_make_context(thread_id="$ctx-thread:localhost"), _matrix_reply_available=True)
    ctx.conversation_reader.latest_thread_event_id = AsyncMock(return_value=None)

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(action="send", thread_id="room", message="hello"),
        )

    assert payload["status"] == "ok"
    assert payload["action"] == "send"
    assert payload["room_id"] == ctx.room_id
    assert payload["thread_id"] is None
    assert payload["event_id"] == "$evt"
    ctx.conversation_reader.latest_thread_event_id.assert_awaited_once_with(
        room_id=ctx.room_id,
        thread_id=None,
        known_latest_thread_event_id=None,
    )
    sent_content = mock_send.await_args.args[2]
    assert sent_content["body"] == "hello"
    assert "m.relates_to" not in sent_content
    # The sentinel is not an event ID, so nothing looks it up as one.
    cast("AsyncMock", ctx.relations.runtime.client.room_get_event).assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_send_rejects_interactive_prompts() -> None:
    """Direct tool sends have no durable identity for recoverable prompts."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id="$ctx-thread:localhost")
    interactive_message = """Please choose.

```interactive
{
  "question": "Which option?",
  "options": [
    {"emoji": "✅", "label": "Approve", "value": "approve"},
    {"emoji": "❌", "label": "Reject", "value": "reject"}
  ]
}
```"""
    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_message(action="send", message=interactive_message))

    assert payload == {
        "status": "error",
        "tool": "matrix_message",
        "action": "send",
        "room_id": ctx.room_id,
        "message": "Interactive prompts are only supported in normal agent responses.",
    }
    mock_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_send_plain_text_skips_interactive_registration_and_reactions() -> None:
    """Plain-text sends should not register interactive state or add reactions."""
    tool = MatrixMessageTools()
    ctx = _make_context()

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ),
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.parse_and_format_interactive",
            wraps=parse_and_format_interactive,
        ) as mock_parse,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_message(action="send", message="hello"))

    assert payload["status"] == "ok"
    mock_parse.assert_called_once_with("hello", extract_mapping=True)


@pytest.mark.asyncio
async def test_matrix_message_send_supports_context_attachments(tmp_path: Path) -> None:
    """Send should accept context att_* IDs and upload them after text."""
    tool = MatrixMessageTools()
    sample_file = tmp_path / "upload.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_upload",
    )
    assert attachment is not None
    ctx = _make_context(storage_path=tmp_path, attachment_ids=("att_upload",))
    ctx.conversation_reader.latest_thread_event_id = AsyncMock(return_value="$evt")

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        patch_send_file_outcome() as mock_send_file,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="hello",
                attachments=["att_upload"],
            ),
        )

    assert payload["status"] == "ok"
    assert payload["event_id"] == "$evt"
    assert payload["thread_id"] == ctx.resolved_thread_id
    assert payload["attachment_event_ids"] == ["$file_evt"]
    assert payload["resolved_attachment_ids"] == ["att_upload"]
    ctx.conversation_reader.latest_thread_event_id.assert_has_awaits(
        [
            call(room_id=ctx.room_id, thread_id=ctx.resolved_thread_id, known_latest_thread_event_id=None),
            # The attachment is told what the text send returned rather than
            # being left to read a projection that has not seen it yet.
            call(room_id=ctx.room_id, thread_id=ctx.resolved_thread_id, known_latest_thread_event_id="$evt"),
        ],
    )
    mock_send.assert_awaited_once()
    mock_send_file.assert_awaited_once_with(
        ctx.client,
        ctx.room_id,
        attachment.local_path,
        filename=attachment.filename,
        mimetype=attachment.mime_type,
        thread_id=ctx.resolved_thread_id,
        latest_thread_event_id="$evt",
        provenance=TurnOutput(ctx.turn_restrictions),
        extra_content={SKIP_MENTIONS_KEY: True},
    )


@pytest.mark.asyncio
async def test_matrix_message_send_with_attachment_in_room_mode_stays_room_level(tmp_path: Path) -> None:
    """Room-mode sends should not auto-thread attachments under the new text event."""
    tool = MatrixMessageTools()
    sample_file = tmp_path / "upload.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_room_mode",
    )
    assert attachment is not None
    ctx = _make_context(
        storage_path=tmp_path,
        attachment_ids=("att_room_mode",),
        thread_id="$ctx-thread:localhost",
        resolved_thread_id=None,
        agent_thread_mode="room",
    )

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        patch_send_file_outcome() as mock_send_file,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="hello",
                attachments=["att_room_mode"],
            ),
        )

    assert payload["status"] == "ok"
    assert payload["event_id"] == "$evt"
    assert payload["thread_id"] is None
    assert payload["attachment_event_ids"] == ["$file_evt"]
    mock_send.assert_awaited_once()
    mock_send_file.assert_awaited_once_with(
        ctx.client,
        ctx.room_id,
        attachment.local_path,
        filename=attachment.filename,
        mimetype=attachment.mime_type,
        thread_id=None,
        latest_thread_event_id=None,
        provenance=TurnOutput(ctx.turn_restrictions),
        extra_content={SKIP_MENTIONS_KEY: True},
    )


@pytest.mark.asyncio
async def test_matrix_message_team_member_send_follows_the_teams_thread_mode(tmp_path: Path) -> None:
    """A team member posts through the team's account, so its send follows the team's thread mode, not its own."""
    tool = MatrixMessageTools()
    sample_file = tmp_path / "upload.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(tmp_path, sample_file, kind="file", attachment_id="att_member")
    assert attachment is not None
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General Agent", thread_mode="room"),
                "helper": AgentConfig(display_name="Helper Agent", thread_mode="thread"),
            },
            teams={"squad": TeamConfig(display_name="Squad", role="Helps", agents=["general", "helper"])},
        ),
        test_runtime_paths(tmp_path),
    )
    # The team's turn context, as the team's bot builds it; the member's tool calls run through the member step.
    team_turn = replace(
        _make_context(
            storage_path=tmp_path,
            attachment_ids=("att_member",),
            thread_id="$ctx-thread:localhost",
            resolved_thread_id=None,
            client_user_id="@mindroom_squad:localhost",
        ),
        agent_name="squad",
        transport_agent_name="squad",
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    [send] = [function for function in adapt_toolkit(tool).functions if function.name == "matrix_message"]

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ),
        patch_send_file_outcome() as mock_send_file,
        tool_runtime_context(team_turn),
    ):
        result = await run_tool_call(
            send,
            {"action": "send", "message": "hello", "attachments": ["att_member"]},
            ToolCallContext(run_id="run-1", session_id="session-1", user_id=None),
            middleware=(_as_member("general", "default"),),
        )

    payload = json.loads(str(result.value))

    assert payload["status"] == "ok"
    assert payload["thread_id"] == "$evt"
    assert mock_send_file.await_args.kwargs["thread_id"] == "$evt"


@pytest.mark.asyncio
async def test_matrix_message_send_with_attachments_keeps_existing_thread(tmp_path: Path) -> None:
    """Send attachments should stay in the existing thread instead of using the text event as a new root."""
    tool = MatrixMessageTools()
    sample_file = tmp_path / "upload.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_reply",
    )
    assert attachment is not None
    ctx = replace(_make_context(storage_path=tmp_path, attachment_ids=("att_reply",)), _matrix_reply_available=True)

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$reply_evt")),
        ) as mock_send,
        patch_send_file_outcome() as mock_send_file,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="hello",
                attachments=["att_reply"],
            ),
        )

    assert payload["status"] == "ok"
    assert payload["event_id"] == "$reply_evt"
    assert payload["thread_id"] == ctx.thread_id
    assert payload["attachment_event_ids"] == ["$file_evt"]
    mock_send.assert_awaited_once()
    mock_send_file.assert_awaited_once_with(
        ctx.client,
        ctx.room_id,
        attachment.local_path,
        filename=attachment.filename,
        mimetype=attachment.mime_type,
        thread_id=ctx.thread_id,
        # The reply text this same call just sent, not the thread root a
        # projection read would still be answering with until its echo lands.
        latest_thread_event_id="$reply_evt",
        provenance=TurnOutput(ctx.turn_restrictions),
        extra_content={SKIP_MENTIONS_KEY: True},
    )


@pytest.mark.asyncio
async def test_matrix_message_send_with_explicit_thread_and_attachments_keeps_existing_thread(
    tmp_path: Path,
) -> None:
    """Send attachments should stay in the explicit thread instead of auto-threading under the new text event."""
    tool = MatrixMessageTools()
    sample_file = tmp_path / "upload.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_explicit_thread",
    )
    assert attachment is not None
    ctx = _make_context(storage_path=tmp_path, attachment_ids=("att_explicit_thread",), thread_id=None)
    explicit_thread_id = "$explicit-thread:localhost"

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$send_evt")),
        ) as mock_send,
        patch_send_file_outcome() as mock_send_file,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="hello",
                thread_id=explicit_thread_id,
                attachments=["att_explicit_thread"],
            ),
        )

    assert payload["status"] == "ok"
    assert payload["event_id"] == "$send_evt"
    assert payload["thread_id"] == explicit_thread_id
    assert payload["attachment_event_ids"] == ["$file_evt"]
    assert payload["resolved_attachment_ids"] == ["att_explicit_thread"]
    mock_send.assert_awaited_once()
    sent_content = mock_send.await_args.args[2]
    relates_to = sent_content.get("m.relates_to", {})
    assert relates_to.get("event_id") == explicit_thread_id
    mock_send_file.assert_awaited_once_with(
        ctx.client,
        ctx.room_id,
        attachment.local_path,
        filename=attachment.filename,
        mimetype=attachment.mime_type,
        thread_id=explicit_thread_id,
        # The text this same call just sent into the explicit thread.
        latest_thread_event_id="$send_evt",
        provenance=TurnOutput(ctx.turn_restrictions),
        extra_content={SKIP_MENTIONS_KEY: True},
    )


@pytest.mark.asyncio
async def test_matrix_message_send_allows_attachment_only(tmp_path: Path) -> None:
    """Send should allow attachments without a text body."""
    tool = MatrixMessageTools()
    sample_file = tmp_path / "upload.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_only",
    )
    assert attachment is not None
    ctx = replace(_make_context(storage_path=tmp_path, attachment_ids=("att_only",)), _matrix_reply_available=True)

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        patch_send_file_outcome() as mock_send_file,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                attachments=["att_only"],
            ),
        )

    assert payload["status"] == "ok"
    assert payload["event_id"] == "$file_evt"
    assert payload["thread_id"] == ctx.resolved_thread_id
    assert payload["attachment_event_ids"] == ["$file_evt"]
    assert payload["resolved_attachment_ids"] == ["att_only"]
    mock_send.assert_not_awaited()
    mock_send_file.assert_awaited_once_with(
        ctx.client,
        ctx.room_id,
        attachment.local_path,
        filename=attachment.filename,
        mimetype=attachment.mime_type,
        thread_id=ctx.resolved_thread_id,
        latest_thread_event_id=ctx.resolved_thread_id,
        provenance=TurnOutput(ctx.turn_restrictions),
        extra_content={SKIP_MENTIONS_KEY: True},
    )


@pytest.mark.asyncio
async def test_matrix_message_send_multiple_attachments_only_auto_threads_under_first_attachment(
    tmp_path: Path,
) -> None:
    """Attachment-only sends should use the first room-level attachment as the thread root for the rest."""
    tool = MatrixMessageTools()
    first_file = tmp_path / "first.txt"
    second_file = tmp_path / "second.txt"
    first_file.write_text("first", encoding="utf-8")
    second_file.write_text("second", encoding="utf-8")
    first_attachment = register_local_attachment(
        tmp_path,
        first_file,
        kind="file",
        attachment_id="att_first",
    )
    second_attachment = register_local_attachment(
        tmp_path,
        second_file,
        kind="file",
        attachment_id="att_second",
    )
    assert first_attachment is not None
    assert second_attachment is not None
    ctx = _make_context(storage_path=tmp_path, attachment_ids=("att_first", "att_second"), thread_id=None)

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_resolved_attachments",
            new=AsyncMock(side_effect=[(["$file_root"], None), (["$file_child"], None)]),
        ) as mock_send_attachments,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                attachments=["att_first", "att_second"],
            ),
        )

    assert payload["status"] == "ok"
    assert payload["event_id"] == "$file_root"
    assert payload["thread_id"] == "$file_root"
    assert payload["attachment_event_ids"] == ["$file_root", "$file_child"]
    assert payload["resolved_attachment_ids"] == ["att_first", "att_second"]
    assert mock_send_attachments.await_args_list[0].args == (ctx,)
    assert mock_send_attachments.await_args_list[0].kwargs == {
        "room_id": ctx.room_id,
        "thread_id": None,
        "attachments": [first_attachment],
        "suppress_push": False,
    }
    assert mock_send_attachments.await_args_list[1].args == (ctx,)
    assert mock_send_attachments.await_args_list[1].kwargs == {
        "room_id": ctx.room_id,
        "thread_id": "$file_root",
        "attachments": [second_attachment],
        "known_latest_thread_event_id": "$file_root",
        "suppress_push": False,
    }


@pytest.mark.asyncio
async def test_matrix_message_send_multiple_attachments_only_in_room_mode_stays_room_level(
    tmp_path: Path,
) -> None:
    """Room-mode sends should not create an attachment thread when sending multiple files."""
    tool = MatrixMessageTools()
    first_file = tmp_path / "first.txt"
    second_file = tmp_path / "second.txt"
    first_file.write_text("first", encoding="utf-8")
    second_file.write_text("second", encoding="utf-8")
    first_attachment = register_local_attachment(
        tmp_path,
        first_file,
        kind="file",
        attachment_id="att_room_first",
    )
    second_attachment = register_local_attachment(
        tmp_path,
        second_file,
        kind="file",
        attachment_id="att_room_second",
    )
    assert first_attachment is not None
    assert second_attachment is not None
    ctx = _make_context(
        storage_path=tmp_path,
        attachment_ids=("att_room_first", "att_room_second"),
        thread_id="$ctx-thread:localhost",
        resolved_thread_id=None,
        agent_thread_mode="room",
    )

    with (
        patch(
            "mindroom.custom_tools.attachments.send_file_message_outcome",
            new=AsyncMock(side_effect=[delivered_matrix_event("$file_one"), delivered_matrix_event("$file_two")]),
        ) as mock_send_file,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                attachments=["att_room_first", "att_room_second"],
            ),
        )

    assert payload["status"] == "ok"
    assert payload["event_id"] == "$file_one"
    assert payload["thread_id"] is None
    assert payload["attachment_event_ids"] == ["$file_one", "$file_two"]
    assert payload["resolved_attachment_ids"] == ["att_room_first", "att_room_second"]
    assert len(mock_send_file.await_args_list) == 2
    first_call = mock_send_file.await_args_list[0]
    second_call = mock_send_file.await_args_list[1]
    assert first_call.args == (ctx.client, ctx.room_id, first_attachment.local_path)
    assert first_call.kwargs == {
        "provenance": TurnOutput(ctx.turn_restrictions),
        "filename": "first.txt",
        "mimetype": None,
        "thread_id": None,
        "latest_thread_event_id": None,
        "extra_content": {SKIP_MENTIONS_KEY: True},
    }
    assert second_call.args == (ctx.client, ctx.room_id, second_attachment.local_path)
    assert second_call.kwargs == {
        "provenance": TurnOutput(ctx.turn_restrictions),
        "filename": "second.txt",
        "mimetype": None,
        "thread_id": None,
        "latest_thread_event_id": "$file_one",
        "extra_content": {SKIP_MENTIONS_KEY: True},
    }


@pytest.mark.asyncio
async def test_matrix_message_send_supports_attachment_file_paths(tmp_path: Path) -> None:
    """Send should auto-register workspace file paths and upload them."""
    tool = MatrixMessageTools(tool_output_workspace_root=tmp_path)
    generated_file = tmp_path / "generated.txt"
    generated_file.write_text("artifact", encoding="utf-8")
    ctx = _make_context(storage_path=tmp_path)

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        patch_send_file_outcome() as mock_send_file,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="hello",
                attachments=[str(generated_file)],
            ),
        )

    assert payload["status"] == "ok"
    assert payload["event_id"] == "$evt"
    assert payload["thread_id"] == ctx.resolved_thread_id
    assert payload["attachment_event_ids"] == ["$file_evt"]
    assert payload["resolved_attachment_ids"][0].startswith("att_")
    assert payload["newly_registered_attachment_ids"] == payload["resolved_attachment_ids"]
    mock_send.assert_awaited_once()
    retained = load_attachment(tmp_path, payload["resolved_attachment_ids"][0])
    assert retained is not None
    assert retained.local_path.read_text(encoding="utf-8") == "artifact"
    mock_send_file.assert_awaited_once_with(
        ctx.client,
        ctx.room_id,
        retained.local_path,
        filename="generated.txt",
        mimetype="text/plain",
        thread_id=ctx.resolved_thread_id,
        latest_thread_event_id="$evt",
        provenance=TurnOutput(ctx.turn_restrictions),
        extra_content={SKIP_MENTIONS_KEY: True},
    )


@pytest.mark.asyncio
async def test_matrix_message_send_resolves_relative_attachment_file_paths_from_workspace(tmp_path: Path) -> None:
    """Relative attachment file paths should resolve from the agent workspace root."""
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    generated_file = workspace_root / "scratch" / "generated.txt"
    generated_file.parent.mkdir()
    generated_file.write_text("artifact", encoding="utf-8")
    tool = MatrixMessageTools(tool_output_workspace_root=workspace_root)
    ctx = _make_context(storage_path=tmp_path)

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ),
        patch_send_file_outcome() as mock_send_file,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="hello",
                attachments=["scratch/generated.txt"],
            ),
        )

    assert payload["status"] == "ok"
    assert payload["attachment_event_ids"] == ["$file_evt"]
    retained = load_attachment(tmp_path, payload["resolved_attachment_ids"][0])
    assert retained is not None
    assert retained.local_path.read_text(encoding="utf-8") == "artifact"
    mock_send_file.assert_awaited_once_with(
        ctx.client,
        ctx.room_id,
        retained.local_path,
        filename="generated.txt",
        mimetype="text/plain",
        thread_id=ctx.resolved_thread_id,
        latest_thread_event_id="$evt",
        provenance=TurnOutput(ctx.turn_restrictions),
        extra_content={SKIP_MENTIONS_KEY: True},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("file_access", ["workspace", "unrestricted"])
async def test_matrix_message_send_outside_workspace_attachment_follows_file_access(
    tmp_path: Path,
    file_access: FileAccess,
) -> None:
    """Unrestricted agents send any readable file by path; workspace agents keep the rejection."""
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    outside_file = tmp_path / "outside" / "report.txt"
    outside_file.parent.mkdir()
    outside_file.write_text("outside", encoding="utf-8")
    tool = MatrixMessageTools(tool_output_workspace_root=workspace_root, file_access=file_access)
    ctx = _make_context(storage_path=tmp_path)

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ),
        patch_send_file_outcome() as mock_send_file,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_message(action="send", attachments=[str(outside_file)]))

    if file_access == "workspace":
        assert payload["status"] == "error"
        assert "inside the agent workspace" in payload["message"]
        mock_send_file.assert_not_awaited()
        return
    assert payload["status"] == "ok"
    assert payload["attachment_event_ids"] == ["$file_evt"]
    assert payload["newly_registered_attachment_ids"]
    assert Path(mock_send_file.await_args.args[2]).read_bytes() == outside_file.read_bytes()


@pytest.mark.asyncio
async def test_matrix_message_send_text_failure_does_not_attempt_attachments(tmp_path: Path) -> None:
    """Attachment sends should not start when the text send fails."""
    tool = MatrixMessageTools()
    sample_file = tmp_path / "upload.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_text_fail",
    )
    assert attachment is not None
    ctx = _make_context(storage_path=tmp_path, attachment_ids=("att_text_fail",))

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(return_value=None),
        ) as mock_send,
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_resolved_attachments",
            new=AsyncMock(),
        ) as mock_send_resolved_attachments,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="hello",
                attachments=["att_text_fail"],
            ),
        )

    assert payload["status"] == "error"
    assert payload["action"] == "send"
    assert payload["message"] == "Failed to send message to Matrix."
    mock_send.assert_awaited_once()
    mock_send_resolved_attachments.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_send_multiple_attachments_only_returns_error_when_first_send_fails(
    tmp_path: Path,
) -> None:
    """Attachment-only auto-threading should stop immediately if the root attachment fails to send."""
    tool = MatrixMessageTools()
    first_file = tmp_path / "first.txt"
    second_file = tmp_path / "second.txt"
    first_file.write_text("first", encoding="utf-8")
    second_file.write_text("second", encoding="utf-8")
    first_attachment = register_local_attachment(
        tmp_path,
        first_file,
        kind="file",
        attachment_id="att_first_fail",
    )
    second_attachment = register_local_attachment(
        tmp_path,
        second_file,
        kind="file",
        attachment_id="att_second_fail",
    )
    assert first_attachment is not None
    assert second_attachment is not None
    ctx = _make_context(
        storage_path=tmp_path,
        attachment_ids=("att_first_fail", "att_second_fail"),
        thread_id=None,
    )

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_resolved_attachments",
            new=AsyncMock(return_value=([], "Failed to send attachment: first")),
        ) as mock_send_attachments,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                attachments=["att_first_fail", "att_second_fail"],
            ),
        )

    assert payload["status"] == "error"
    assert payload["event_id"] is None
    assert payload["thread_id"] is None
    assert payload["attachment_event_ids"] == []
    assert payload["resolved_attachment_ids"] == ["att_first_fail", "att_second_fail"]
    assert payload["newly_registered_attachment_ids"] == []
    assert "Failed to send attachment" in payload["message"]
    mock_send_attachments.assert_awaited_once_with(
        ctx,
        room_id=ctx.room_id,
        thread_id=None,
        attachments=[first_attachment],
        suppress_push=False,
    )


@pytest.mark.asyncio
async def test_matrix_message_accepts_register_attachment_ids_across_task_boundaries(tmp_path: Path) -> None:
    """matrix_message should accept attachment IDs registered by a prior tool call in another task."""
    matrix_tool = MatrixMessageTools()
    attachment_tool = AttachmentTools(tool_output_workspace_root=tmp_path)
    generated_file = tmp_path / "generated.txt"
    generated_file.write_text("artifact", encoding="utf-8")
    ctx = _make_context(storage_path=tmp_path)
    ctx.conversation_reader.latest_thread_event_id = AsyncMock(return_value=ctx.thread_id)

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ) as mock_send,
        patch_send_file_outcome() as mock_send_file,
        tool_runtime_context(ctx),
    ):
        register_payload = json.loads(
            await asyncio.create_task(attachment_tool.attachment("register", path=str(generated_file))),
        )
        attachment_id = register_payload["attachment_id"]
        payload = json.loads(
            await asyncio.create_task(
                matrix_tool.matrix_message(
                    action="send",
                    message="hello",
                    attachments=[attachment_id],
                ),
            ),
        )

    assert register_payload["status"] == "ok"
    assert payload["status"] == "ok"
    assert payload["event_id"] == "$evt"
    assert payload["attachment_event_ids"] == ["$file_evt"]
    assert payload["resolved_attachment_ids"] == [attachment_id]
    mock_send.assert_awaited_once()
    mock_send_file.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "reaction"),
    [("🔥", "🔥"), ("  🔥  ", "🔥"), (None, "👍"), ("   ", "👍")],
)
async def test_matrix_message_react_happy_path(message: str | None, reaction: str) -> None:
    """React action should send a stripped Matrix annotation, defaulting to a thumbs-up."""
    tool = MatrixMessageTools()
    ctx = replace(_make_context(), _matrix_reply_available=True)
    response = MagicMock(spec=nio.RoomSendResponse)
    response.event_id = "$react"
    ctx.client.room_send.return_value = response

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="react", message=message, event_id="$target"))

    assert payload["status"] == "ok"
    assert payload["action"] == "react"
    assert payload["reacted_event_id"] == "$target"
    assert payload["reaction"] == reaction
    ctx.client.room_send.assert_awaited_once_with(
        room_id=ctx.room_id,
        message_type="m.reaction",
        content={
            "m.relates_to": {
                "rel_type": "m.annotation",
                "event_id": "$target",
                "key": reaction,
            },
        },
        ignore_unverified_devices=True,
    )


@pytest.mark.asyncio
async def test_matrix_message_react_skips_interactive_processing() -> None:
    """React action should not touch interactive-question helpers."""
    tool = MatrixMessageTools()
    ctx = _make_context()
    response = MagicMock(spec=nio.RoomSendResponse)
    response.event_id = "$react"
    ctx.client.room_send.return_value = response

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.parse_and_format_interactive",
        ) as mock_parse,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_message(action="react", message="🔥", event_id="$target"))

    assert payload["status"] == "ok"
    mock_parse.assert_not_called()


@pytest.mark.asyncio
async def test_matrix_message_edit_rejects_interactive_prompts() -> None:
    """Direct tool edits cannot durably own a prompt revision."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id="$ctx-thread:localhost")
    interactive_message = """Updated prompt.

``` Interactive json
{
  "question": "Which option?",
  "options": [
    {"emoji": "✅", "label": "Approve", "value": "approve"},
    {"emoji": "❌", "label": "Reject", "value": "reject"}
  ]
}
```"""

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.edit_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$edit_evt")),
        ) as mock_edit,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_message(action="edit", message=interactive_message, event_id="$target"))

    assert payload == {
        "status": "error",
        "tool": "matrix_message",
        "action": "edit",
        "room_id": ctx.room_id,
        "message": "Interactive prompts are only supported in normal agent responses.",
    }
    mock_edit.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_edit_plain_text_carries_no_interactive_prompt() -> None:
    """Editing away an interactive block should leave prompt metadata off the wire."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id="$ctx-thread:localhost")
    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.edit_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$edit_evt")),
        ) as edit_result,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_message(action="edit", message="updated text", event_id="$target"))

    assert payload["status"] == "ok"
    assert "io.mindroom.interactive" not in edit_result.await_args.args[3]


def test_resolved_visible_message_to_dict_includes_msgtype() -> None:
    """Thread-list serialization should preserve the visible Matrix msgtype."""
    message = make_visible_message(
        event_id="$notice",
        body="notice",
        content={"body": "notice", "msgtype": "m.notice"},
    )

    assert message.to_dict()["msgtype"] == "m.notice"


@pytest.mark.asyncio
async def test_matrix_message_read_thread_enforces_max_limit() -> None:
    """Thread reads should be bounded by the configured max limit."""
    tool = MatrixMessageTools()
    ctx = replace(_make_context(), _matrix_reply_available=True)
    thread_messages = [
        make_visible_message(event_id=f"${index}", timestamp=index, body=f"m{index}") for index in range(100)
    ]
    serve_conversation_reader(ctx.conversation_reader, thread_messages)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="read", limit=999))

    assert payload["status"] == "ok"
    assert payload["limit"] == MatrixMessageTools._MAX_READ_LIMIT
    assert len(payload["messages"]) == MatrixMessageTools._MAX_READ_LIMIT
    ctx.conversation_reader.read_strict.assert_awaited_once_with(
        room_id=ctx.room_id,
        thread_id=ctx.thread_id,
        limit=HYDRATED_PROMPT_WINDOW_MESSAGES,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("known_sender", [True, False], ids=["known-sender", "unknown-sender"])
async def test_matrix_message_read_thread_marks_own_messages_editable(*, known_sender: bool) -> None:
    """Only the agent's own thread rows are marked editable, and only when its sender is known."""
    tool = MatrixMessageTools()
    ctx = _make_context()
    if not known_sender:
        ctx.client.user_id = None
    thread_messages = [
        make_visible_message(event_id="$one", timestamp=1, sender="@alice:localhost", body="earlier message"),
        make_visible_message(
            event_id="$two",
            timestamp=2,
            sender="@mindroom_general:localhost",
            body="latest message",
        ),
    ]
    serve_conversation_reader(ctx.conversation_reader, thread_messages)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="read"))

    assert payload["status"] == "ok"
    assert payload["action"] == "read"
    assert payload["thread_id"] == ctx.thread_id
    assert "edit_options" not in payload
    assert [(row["event_id"], row["can_edit"]) for row in payload["messages"]] == [
        ("$one", False),
        ("$two", known_sender),
    ]


@pytest.mark.asyncio
async def test_matrix_message_read_returns_thread_messages() -> None:
    """A thread read from the room timeline still selects the latest requested rows."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None)
    ctx.client.user_id = "@mindroom_general:localhost"
    thread_messages = [
        make_visible_message(event_id="$one", timestamp=1, sender="@mindroom_general:localhost", body="first"),
        make_visible_message(event_id="$two", timestamp=2, sender="@alice:localhost", body="second"),
    ]
    serve_conversation_reader(ctx.conversation_reader, thread_messages)

    with tool_runtime_context(ctx):
        payload = json.loads(
            await tool.matrix_message(
                action="read",
                thread_id="$thread-other:localhost",
                limit=1,
            ),
        )

    assert payload["status"] == "ok"
    assert payload["action"] == "read"
    assert payload["thread_id"] == "$thread-other:localhost"
    assert [(row["event_id"], row["body"]) for row in payload["messages"]] == [("$two", "second")]
    ctx.conversation_reader.read_strict.assert_awaited_with(
        room_id=ctx.room_id,
        thread_id="$thread-other:localhost",
        limit=HYDRATED_PROMPT_WINDOW_MESSAGES,
    )


@pytest.mark.asyncio
async def test_matrix_message_read_thread_distinguishes_replies_from_continuations() -> None:
    """The Matrix compatibility fallback is not an explicit reply to another post."""
    ctx = _make_context(thread_id="$root")
    serve_conversation_reader(
        ctx.conversation_reader,
        [
            make_visible_message(event_id="$root", timestamp=1, body="Root"),
            make_visible_message(
                event_id="$continuation",
                timestamp=2,
                body="New thought",
                thread_id="$root",
                content={"m.relates_to": build_thread_relation("$root", latest_thread_event_id="$root")},
            ),
            make_visible_message(
                event_id="$reply",
                timestamp=3,
                body="Reply to the new thought",
                thread_id="$root",
                content={"m.relates_to": build_thread_relation("$root", reply_to_event_id="$continuation")},
            ),
        ],
    )

    with tool_runtime_context(ctx):
        payload = json.loads(await MatrixMessageTools().matrix_message(action="read"))

    root, continuation, reply = payload["messages"]
    assert "reply_to_event_id" not in root
    assert "reply_to_event_id" not in continuation
    assert reply["reply_to_event_id"] == "$continuation"


@pytest.mark.asyncio
async def test_matrix_message_read_of_a_fork_starts_with_its_parent_up_to_the_fork_point() -> None:
    """Reading a fork returns the parent's messages up to the fork point, then the fork's own."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None)
    reference = {FORK_CONTENT_KEY: {"thread_id": "$parent", "event_id": "$kept"}}
    threads = {
        "$parent": [
            make_visible_message(event_id="$parent", body="root"),
            make_visible_message(event_id="$kept", thread_id="$parent", body="kept"),
            make_visible_message(event_id="$later", thread_id="$parent", body="after the fork point"),
        ],
        "$fork": [make_visible_message(event_id="$fork", content={"body": "forked", **reference})],
    }

    async def read(_reader: object, _room_id: str, thread_id: str) -> ThreadHistoryResult:
        return thread_history_result(threads[thread_id], is_full_history=True)

    with (
        tool_runtime_context(ctx),
        patch("mindroom.custom_tools.matrix_conversation_operations.complete_thread_history", side_effect=read),
    ):
        payload = json.loads(await tool.matrix_message(action="read", thread_id="$fork"))

    assert payload["status"] == "ok"
    assert [message["event_id"] for message in payload["messages"]] == ["$parent", "$kept", "$fork"]


@pytest.mark.asyncio
@pytest.mark.parametrize("authorized", [True, False], ids=["authorized", "denied-outsider"])
async def test_matrix_message_read_cross_room_fork_auth_room_id_and_editability(*, authorized: bool) -> None:
    """Reads enforce fork auth and mark the source room, without offering foreign edits."""
    tool = MatrixMessageTools()
    source_room_id = "!source:localhost"
    ctx = _make_context(thread_id=None, requester_id="@user:localhost")
    target_room = ctx.client.rooms[ctx.room_id]
    target_room.add_member("@user:localhost", "User", None)
    if not authorized:
        target_room.add_member("@outsider:localhost", "Outsider", None)
    source_room = nio.MatrixRoom(source_room_id, ctx.client.user_id)
    source_room.members_synced = True
    source_room.add_member(ctx.client.user_id, "General Agent", None)
    source_room.add_member("@user:localhost", "User", None)
    ctx.client.rooms[source_room_id] = source_room
    ctx.client.room_get_state = make_room_get_state_mock(ctx.client)

    reference = {FORK_CONTENT_KEY: {"room_id": source_room_id, "thread_id": "$parent", "event_id": "$kept"}}
    threads = {
        (source_room_id, "$parent"): [
            make_visible_message(event_id="$parent", sender="@user:localhost", body="source root"),
            make_visible_message(event_id="$kept", thread_id="$parent", sender=ctx.client.user_id, body="source bot"),
            make_visible_message(event_id="$later", thread_id="$parent", sender="@user:localhost", body="after cut"),
        ],
        (ctx.room_id, "$fork"): [
            make_visible_message(event_id="$fork", sender="@user:localhost", content={"body": "forked", **reference}),
            make_visible_message(event_id="$reply", thread_id="$fork", sender=ctx.client.user_id, body="target bot"),
        ],
    }

    async def read(_reader: object, room_id: str, thread_id: str) -> ThreadHistoryResult:
        return thread_history_result(threads[(room_id, thread_id)], is_full_history=True)

    with (
        tool_runtime_context(ctx),
        patch("mindroom.custom_tools.matrix_conversation_operations.complete_thread_history", side_effect=read),
    ):
        payload = json.loads(await tool.matrix_message(action="read", thread_id="$fork"))

    assert payload["status"] == "ok"
    if not authorized:
        assert [message["event_id"] for message in payload["messages"]] == ["$fork", "$reply"]
        assert all("room_id" not in message for message in payload["messages"])
        assert [row["can_edit"] for row in payload["messages"]] == [False, True]
        return

    assert [message["event_id"] for message in payload["messages"]] == ["$parent", "$kept", "$fork", "$reply"]
    assert [message.get("room_id") for message in payload["messages"]] == [
        source_room_id,
        source_room_id,
        None,
        None,
    ]
    assert [row.get("can_edit") for row in payload["messages"]] == [None, None, False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "expect_prefix"),
    [
        ("output_unencrypted", False),
        ("output_has_outsider", False),
        ("output_world_readable", False),
        ("output_authorized", True),
    ],
)
async def test_matrix_message_read_from_room_c_checks_output_room_policy(
    *,
    case: str,
    expect_prefix: bool,
) -> None:
    """Reading Room B's fork of Room A from Room C enforces Room C's encryption, audience, and visibility."""
    tool = MatrixMessageTools()
    room_a_id = "!room-a:localhost"
    room_b_id = "!room-b:localhost"
    ctx = _make_context(thread_id=None, requester_id="@user:localhost")
    ctx.client.olm = MagicMock()
    room_c = ctx.client.rooms[ctx.room_id]
    room_c.members_synced = True
    room_c.encrypted = case != "output_unencrypted"
    room_c.add_member("@user:localhost", "User", None)
    if case == "output_has_outsider":
        room_c.add_member("@outsider:localhost", "Outsider", None)
    if case == "output_world_readable":
        room_c.history_visibility = "world_readable"

    room_a = nio.MatrixRoom(room_a_id, ctx.client.user_id)
    room_a.members_synced = True
    room_a.encrypted = True
    room_a.add_member(ctx.client.user_id, "General Agent", None)
    room_a.add_member("@user:localhost", "User", None)

    room_b = nio.MatrixRoom(room_b_id, ctx.client.user_id)
    room_b.members_synced = True
    room_b.encrypted = True
    room_b.add_member(ctx.client.user_id, "General Agent", None)
    room_b.add_member("@user:localhost", "User", None)

    ctx.client.rooms[room_a_id] = room_a
    ctx.client.rooms[room_b_id] = room_b
    ctx.client.room_get_state = make_room_get_state_mock(ctx.client)

    reference = {FORK_CONTENT_KEY: {"room_id": room_a_id, "thread_id": "$parent-a", "event_id": "$kept-a"}}
    threads = {
        (room_a_id, "$parent-a"): [
            make_visible_message(event_id="$parent-a", sender="@user:localhost", body="secret room A root"),
            make_visible_message(event_id="$kept-a", thread_id="$parent-a", sender=ctx.client.user_id, body="A reply"),
        ],
        (room_b_id, "$fork-b"): [
            make_visible_message(event_id="$fork-b", sender="@user:localhost", content={"body": "forked", **reference}),
            make_visible_message(event_id="$reply-b", thread_id="$fork-b", sender=ctx.client.user_id, body="B reply"),
        ],
    }

    async def read(_reader: object, room_id: str, thread_id: str) -> ThreadHistoryResult:
        return thread_history_result(threads[(room_id, thread_id)], is_full_history=True)

    with (
        tool_runtime_context(ctx),
        patch("mindroom.custom_tools.matrix_conversation_operations.complete_thread_history", side_effect=read),
    ):
        payload = json.loads(await tool.matrix_message(action="read", room_id=room_b_id, thread_id="$fork-b"))

    assert payload["status"] == "ok"
    if not expect_prefix:
        assert [message["event_id"] for message in payload["messages"]] == ["$fork-b", "$reply-b"]
        assert all("room_id" not in message for message in payload["messages"])
        return

    assert [message["event_id"] for message in payload["messages"]] == ["$parent-a", "$kept-a", "$fork-b", "$reply-b"]
    assert [message.get("room_id") for message in payload["messages"]] == [room_a_id, room_a_id, None, None]


@pytest.mark.asyncio
async def test_matrix_message_read_preserves_notice_messages() -> None:
    """Thread reads should surface notice msgtypes unchanged."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None)
    thread_messages = [
        make_visible_message(event_id="$one", timestamp=1, sender="@alice:localhost", body="first"),
        make_visible_message(
            event_id="$notice",
            timestamp=2,
            sender="@mindroom_general:localhost",
            body="Compacted 12 messages",
            content={"body": "Compacted 12 messages", "msgtype": "m.notice"},
        ),
    ]
    serve_conversation_reader(ctx.conversation_reader, thread_messages)

    with tool_runtime_context(ctx):
        payload = json.loads(
            await tool.matrix_message(
                action="read",
                thread_id="$thread-other:localhost",
                limit=2,
            ),
        )

    assert payload["status"] == "ok"
    assert [row["event_id"] for row in payload["messages"]] == ["$one", "$notice"]
    assert payload["messages"][1]["msgtype"] == "m.notice"
    ctx.conversation_reader.read_strict.assert_awaited_with(
        room_id=ctx.room_id,
        thread_id="$thread-other:localhost",
        limit=HYDRATED_PROMPT_WINDOW_MESSAGES,
    )


@pytest.mark.asyncio
async def test_matrix_message_read_room_happy_path() -> None:
    """Room reads should resolve message events when no thread is active."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None)
    response = nio.RoomMessagesResponse.from_dict(
        {
            "chunk": [
                {
                    "type": "m.room.message",
                    "event_id": "$evt",
                    "sender": "@alice:localhost",
                    "origin_server_ts": 1,
                    "content": {"msgtype": "m.text", "body": "hello"},
                },
            ],
            "start": "s",
            "end": "e",
        },
        ctx.room_id,
    )
    ctx.client.room_messages.return_value = response

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="read", limit=5))

    assert payload["status"] == "ok"
    assert payload["limit"] == 5
    assert [(message["event_id"], message["body"]) for message in payload["messages"]] == [("$evt", "hello")]
    ctx.client.room_messages.assert_awaited_once_with(
        ctx.room_id,
        limit=5,
        direction=nio.MessageDirection.back,
        message_filter={"types": [*VISIBLE_MESSAGE_EVENT_TYPES, "m.room.encrypted"]},
    )


@pytest.mark.asyncio
async def test_matrix_message_read_room_includes_every_msgtype_that_carries_a_body() -> None:
    """A room read keeps text, notices, emotes, and media: one rule, not a curated list.

    The room read shares the thread read's visible-message rule, so it returns
    every `m.room.message` that carries a body, the same conversation an agent
    watching it live sees.
    """
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None)
    response = nio.RoomMessagesResponse.from_dict(
        {
            "chunk": [
                {
                    "type": "m.room.message",
                    "event_id": "$image",
                    "sender": "@alice:localhost",
                    "origin_server_ts": 4,
                    "content": {
                        "msgtype": "m.image",
                        "body": "the original caption",
                        "url": "mxc://localhost/picture",
                    },
                },
                {
                    "type": "m.room.message",
                    "event_id": "$caption-edit",
                    "sender": "@alice:localhost",
                    "origin_server_ts": 5,
                    "content": {
                        "msgtype": "m.image",
                        "body": "* the corrected caption",
                        "url": "mxc://localhost/picture",
                        "m.relates_to": {"rel_type": "m.replace", "event_id": "$image"},
                        "m.new_content": {
                            "msgtype": "m.image",
                            "body": "the corrected caption",
                            "url": "mxc://localhost/picture",
                            "filename": "picture.png",
                            ATTACHMENT_IDS_KEY: ["att_picture", " att_picture ", "../not-an-id", "Makefile"],
                            "m.relates_to": {"m.in_reply_to": {"event_id": "$emote"}},
                        },
                    },
                },
                {
                    "type": "m.room.message",
                    "event_id": "$emote",
                    "sender": "@alice:localhost",
                    "origin_server_ts": 3,
                    "content": {
                        "msgtype": "m.emote",
                        "body": "waves at the bot",
                        "m.relates_to": {"m.in_reply_to": {"event_id": "$text"}},
                    },
                },
                {
                    "type": "m.room.message",
                    "event_id": "$notice",
                    "sender": "@mindroom:localhost",
                    "origin_server_ts": 2,
                    "content": {"msgtype": "m.notice", "body": "Compacted 12 messages"},
                },
                {
                    "type": "m.room.message",
                    "event_id": "$text",
                    "sender": "@alice:localhost",
                    "origin_server_ts": 1,
                    "content": {"msgtype": "m.text", "body": "hello"},
                },
            ],
            "start": "s",
            "end": "e",
        },
        ctx.room_id,
    )
    ctx.client.room_messages.return_value = response

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="read", limit=5))

    assert payload["status"] == "ok"
    assert [(message["event_id"], message["body"], message.get("msgtype")) for message in payload["messages"]] == [
        ("$text", "hello", None),
        ("$notice", "Compacted 12 messages", "m.notice"),
        ("$emote", "waves at the bot", "m.emote"),
        # One row, carrying the caption its sender corrected. The picture is
        # folded like any other edited message: the read is ordered by the
        # original's timestamp and reports the revision that is current.
        ("$image", "the corrected caption", "m.image"),
    ]
    assert payload["messages"][-2]["reply_to_event_id"] == "$text"
    image = payload["messages"][-1]
    assert image["latest_event_id"] == "$caption-edit"
    assert "reply_to_event_id" not in image
    assert image["filename"] == "picture.png"
    assert image["attachment_ids"] == ["att_picture"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "mxc_uri"),
    [
        pytest.param({"msgtype": "m.image", "url": "mxc://localhost/picture"}, "mxc://localhost/picture", id="native"),
        pytest.param({"msgtype": "m.text", "url": "mxc://localhost/picture"}, None, id="text"),
        pytest.param({"msgtype": "m.image", "url": "https://example.org/picture"}, None, id="web-url"),
        pytest.param({"msgtype": "m.image", "url": "mxc://localhost/picture?x"}, None, id="invalid-mxc"),
        pytest.param(
            {
                "msgtype": "m.file",
                "url": "mxc://localhost/sidecar",
                "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
            },
            None,
            id="text-sidecar",
        ),
        pytest.param(
            {
                "msgtype": "m.image",
                "url": "mxc://localhost/picture",
                "file": {"url": "mxc://localhost/encrypted", "key": {"k": "not-for-models"}},
            },
            None,
            id="encrypted",
        ),
    ],
)
async def test_matrix_message_read_keeps_only_the_plain_native_media_handle(
    content: dict[str, object],
    mxc_uri: str | None,
) -> None:
    """Only native, unencrypted Matrix media URLs survive without raw metadata."""
    ctx = _make_context()
    media = make_visible_message(
        event_id="$media",
        body="Picture",
        content={**content, "info": {"thumbnail_url": "mxc://localhost/thumbnail"}},
    )
    serve_conversation_reader(ctx.conversation_reader, [media])

    with tool_runtime_context(ctx):
        [row] = json.loads(await MatrixMessageTools().matrix_message(action="read"))["messages"]

    assert row.get("mxc_uri") == mxc_uri
    assert row.keys().isdisjoint({"attachment_ids", "content", "url", "file", "info"})


@pytest.mark.asyncio
async def test_matrix_message_read_room_folds_a_text_edit_onto_the_picture_it_corrects() -> None:
    """A text edit of a picture folds onto the picture instead of inventing a message.

    A replacement may change the msgtype. The read keeps the original, so the
    fold reports one row at the picture's own position carrying the edit's
    text, rather than a message reconstructed from the edit alone.
    """
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None)
    response = nio.RoomMessagesResponse.from_dict(
        {
            "chunk": [
                {
                    "type": "m.room.message",
                    "event_id": "$edit",
                    "sender": "@alice:localhost",
                    "origin_server_ts": 2,
                    "content": {
                        "msgtype": "m.text",
                        "body": "* words instead",
                        "m.relates_to": {"rel_type": "m.replace", "event_id": "$image"},
                        "m.new_content": {"msgtype": "m.text", "body": "words instead"},
                    },
                },
                {
                    "type": "m.room.message",
                    "event_id": "$image",
                    "sender": "@alice:localhost",
                    "origin_server_ts": 1,
                    "content": {
                        "msgtype": "m.image",
                        "body": "the original caption",
                        "url": "mxc://localhost/picture",
                    },
                },
            ],
            "start": "s",
            "end": "e",
        },
        ctx.room_id,
    )
    ctx.client.room_messages.return_value = response

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="read", limit=5))

    assert payload["status"] == "ok"
    assert len(payload["messages"]) == 1
    message = payload["messages"][0]
    assert message["event_id"] == "$image"
    assert message["body"] == "words instead"
    assert message["latest_event_id"] == "$edit"
    # The original's own position, and a placement that is a fact rather than a
    # reconstruction.
    assert message["timestamp"] == 1
    assert "thread_id_unknown" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("origin_content", "automation_origin"),
    [
        ({SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND}, None),
        ({SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND}, SCHEDULED_SOURCE_KIND),
        (
            {SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND, AUTOMATION_ORIGIN_KEY: EXTERNAL_TRIGGER_SOURCE_KIND},
            EXTERNAL_TRIGGER_SOURCE_KIND,
        ),
    ],
)
async def test_matrix_message_read_room_preserves_only_trusted_attribution(
    origin_content: dict[str, str],
    automation_origin: str | None,
) -> None:
    """Room reads distinguish automation from ordinary relays and ignore forged attribution."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None)
    user_text = "🔧 `shell` [1]\n\nExample marker syntax."
    hook = {SOURCE_KIND_KEY: HOOK_SOURCE_KIND, HOOK_SOURCE_KEY: "build:progress"}
    response = nio.RoomMessagesResponse.from_dict(
        {
            "chunk": [
                {
                    "type": "m.room.message",
                    "event_id": "$hook",
                    "sender": "@mindroom_general:localhost",
                    "origin_server_ts": 3,
                    "content": {
                        "msgtype": "m.text",
                        "body": "Build complete",
                        ORIGINAL_SENDER_KEY: "@sender:localhost",
                        **hook,
                    },
                },
                {
                    "type": "m.room.message",
                    "event_id": "$agent",
                    "sender": "@mindroom_general:localhost",
                    "origin_server_ts": 2,
                    "content": {
                        "msgtype": "m.notice",
                        "body": "Answer\n\n⏳ Preparing isolated worker...",
                        STREAM_VISIBLE_BODY_KEY: "Answer",
                        ORIGINAL_SENDER_KEY: "@sender:localhost",
                        **origin_content,
                    },
                },
                {
                    "type": "m.room.message",
                    "event_id": "$text",
                    "sender": "@alice:localhost",
                    "origin_server_ts": 1,
                    "content": {
                        "msgtype": "m.text",
                        "body": user_text,
                        ORIGINAL_SENDER_KEY: "@forged:localhost",
                        **hook,
                    },
                },
            ],
            "start": "s",
            "end": "e",
        },
        ctx.room_id,
    )
    ctx.client.room_messages.return_value = response

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.trusted_visible_sender_ids",
            wraps=trusted_visible_sender_ids,
        ) as mock_trusted_sender_ids,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_message(action="read", limit=5))

    assert payload["status"] == "ok"
    # The trusted sender's canonical body wins over its transport text, which is
    # only true if the derived trust set reached the resolution.
    assert [(message["event_id"], message["body"]) for message in payload["messages"]] == [
        ("$text", user_text),
        ("$agent", "Answer"),
        ("$hook", "Build complete"),
    ]
    user, agent, hook_row = payload["messages"]
    assert "original_sender" not in user
    assert "hook_source" not in user
    assert "automation_origin" not in user
    assert agent["sender"] == ctx.client.user_id
    assert agent["original_sender"] == "@sender:localhost"
    assert "hook_source" not in agent
    assert "can_edit" not in agent
    assert agent.get("automation_origin") == automation_origin
    assert hook_row["original_sender"] == "@sender:localhost"
    assert hook_row["hook_source"] == "build:progress"
    mock_trusted_sender_ids.assert_called_once_with(ctx.config, ctx.runtime_paths)


@pytest.mark.asyncio
async def test_matrix_message_read_room_collapses_edits_into_one_message() -> None:
    """A room read must report an edited message once, at its newest revision.

    The thread read reads the projection, which stores one row per logical
    message, so an edit revises a message rather than adding one. A room read
    paginates the raw timeline, where every revision is its own
    ``m.room.message`` event, and a model handed one message per revision reads
    a corrected sentence as several people saying nearly the same thing.
    """
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None)
    revisions = [
        {
            "type": "m.room.message",
            "event_id": f"$edit-{index}",
            "sender": "@alice:localhost",
            "origin_server_ts": index,
            "content": {
                "msgtype": "m.text",
                "body": f"* revision {index}",
                "m.new_content": {"msgtype": "m.text", "body": f"revision {index}"},
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
            },
        }
        for index in (3, 2)
    ]
    response = nio.RoomMessagesResponse.from_dict(
        {
            "chunk": [
                *revisions,
                {
                    "type": "m.room.message",
                    "event_id": "$original",
                    "sender": "@alice:localhost",
                    "origin_server_ts": 1,
                    "content": {"msgtype": "m.text", "body": "first draft"},
                },
            ],
            "start": "s",
            "end": "e",
        },
        ctx.room_id,
    )
    ctx.client.room_messages.return_value = response

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="read", limit=5))

    assert payload["status"] == "ok"
    assert [message["event_id"] for message in payload["messages"]] == ["$original"]
    assert payload["messages"][0]["body"] == "revision 3"
    assert payload["messages"][0]["latest_event_id"] == "$edit-3"


@pytest.mark.asyncio
async def test_matrix_message_read_room_does_not_place_an_off_window_message_in_the_room() -> None:
    """A revision whose message scrolled out of the window must not be reported as room-level.

    A streaming answer is one message and many revisions, so a window of raw events easily holds
    the revisions without the reply they revise. The reply's thread lives on that reply alone --
    Matrix has the replacement inherit ``m.relates_to`` rather than restate it, so no client puts
    it on an edit -- which leaves the fold with a message it cannot place. Reporting no thread
    reads as room level, and an agent following up on its own answer then posts outside the thread
    the answer belongs to.
    """
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None)
    edit_content = build_edit_event_content(
        event_id="$agent-reply",
        new_content={"msgtype": "m.notice", "body": "final answer"},
        new_text="final answer",
    )
    response = nio.RoomMessagesResponse.from_dict(
        {
            "chunk": [
                {
                    "type": "m.room.message",
                    "event_id": "$edit",
                    "sender": "@mindroom_general:localhost",
                    "origin_server_ts": 20,
                    "content": edit_content,
                },
            ],
            "start": "s",
            "end": "e",
        },
        ctx.room_id,
    )
    ctx.client.room_messages.return_value = response

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="read", limit=5))

    assert payload["status"] == "ok"
    message = payload["messages"][0]
    assert (message["event_id"], message["body"]) == ("$agent-reply", "final answer")
    assert "thread_id" not in message
    assert message["thread_id_unknown"] is True


@pytest.mark.asyncio
async def test_matrix_message_read_room_sentinel_uses_room_timeline() -> None:
    """thread_id='room' should bypass the current thread and read the room timeline."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id="$ctx-thread:localhost")
    response = nio.RoomMessagesResponse.from_dict(
        {
            "chunk": [
                {
                    "type": "m.room.message",
                    "event_id": "$evt",
                    "sender": "@alice:localhost",
                    "origin_server_ts": 1,
                    "content": {"msgtype": "m.text", "body": "hello from room"},
                },
            ],
            "start": "s",
            "end": "e",
        },
        ctx.room_id,
    )
    ctx.client.room_messages.return_value = response

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="read", thread_id="room", limit=5))

    assert payload["status"] == "ok"
    assert payload["action"] == "read"
    assert payload["limit"] == 5
    assert [(message["event_id"], message["body"]) for message in payload["messages"]] == [
        ("$evt", "hello from room"),
    ]
    assert "thread_id" not in payload
    ctx.client.room_messages.assert_awaited_once_with(
        ctx.room_id,
        limit=5,
        direction=nio.MessageDirection.back,
        message_filter={"types": [*VISIBLE_MESSAGE_EVENT_TYPES, "m.room.encrypted"]},
    )
    ctx.conversation_reader.read_strict.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_read_explicit_thread_id_still_reads_that_thread() -> None:
    """Explicit thread IDs should win over runtime thread fallback for read."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id="$ctx-thread:localhost")
    thread_messages = [
        make_visible_message(event_id="$one", timestamp=1, body="first"),
        make_visible_message(event_id="$two", timestamp=2, body="second"),
    ]
    serve_conversation_reader(ctx.conversation_reader, thread_messages)

    with tool_runtime_context(ctx):
        payload = json.loads(
            await tool.matrix_message(action="read", thread_id="$thread-other:localhost", limit=1),
        )

    assert payload["status"] == "ok"
    assert payload["action"] == "read"
    assert payload["thread_id"] == "$thread-other:localhost"
    assert [(row["event_id"], row["body"]) for row in payload["messages"]] == [("$two", "second")]
    ctx.conversation_reader.read_strict.assert_awaited_with(
        room_id=ctx.room_id,
        thread_id="$thread-other:localhost",
        limit=HYDRATED_PROMPT_WINDOW_MESSAGES,
    )
    ctx.client.room_messages.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_send_to_a_thread_reply_posts_in_its_thread() -> None:
    """A reply event ID as thread_id sends into that reply's thread, since Matrix rejects a reply as a thread root."""
    tool = MatrixMessageTools()
    ctx = replace(
        _make_context(),
        _matrix_reply_available=True,
        relations=make_thread_reply_lookup("$reply-in-thread:localhost", "$root:localhost"),
    )

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$send_evt")),
        ) as mock_send,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(action="send", message="hello", thread_id="$reply-in-thread:localhost"),
        )

    assert payload["status"] == "ok"
    assert payload["thread_id"] == "$root:localhost"
    relates_to = mock_send.await_args.args[2]["m.relates_to"]
    assert relates_to["rel_type"] == "m.thread"
    assert relates_to["event_id"] == "$root:localhost"


@pytest.mark.asyncio
async def test_matrix_message_send_keeps_a_thread_id_whose_lookup_fails() -> None:
    """A thread_id whose thread cannot be looked up is sent as given instead of failing the tool."""
    tool = MatrixMessageTools()
    rich_reply = {
        "msgtype": "m.text",
        "body": "reply",
        "m.relates_to": {"m.in_reply_to": {"event_id": "$parent:localhost"}},
    }
    relations = make_relation_lookup(
        client=event_serving_client("$rich-reply:localhost", content=rich_reply),
        failure=RuntimeError("journal unavailable"),
    )
    ctx = replace(_make_context(thread_id=None), relations=relations)

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$send_evt")),
        ) as mock_send,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(action="send", message="hello", thread_id="$rich-reply:localhost"),
        )

    assert payload["status"] == "ok"
    assert payload["thread_id"] == "$rich-reply:localhost"
    assert mock_send.await_args.args[2]["m.relates_to"]["event_id"] == "$rich-reply:localhost"


@pytest.mark.asyncio
async def test_matrix_message_read_of_a_thread_reply_reads_its_thread() -> None:
    """A reply event ID as thread_id reads the whole thread the reply belongs to."""
    tool = MatrixMessageTools()
    ctx = replace(
        _make_context(thread_id=None),
        relations=make_thread_reply_lookup("$reply-in-thread:localhost", "$root:localhost"),
    )
    serve_conversation_reader(ctx.conversation_reader, [make_visible_message(event_id="$root:localhost", body="root")])

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="read", thread_id="$reply-in-thread:localhost"))

    assert payload["status"] == "ok"
    assert payload["thread_id"] == "$root:localhost"
    ctx.conversation_reader.read_strict.assert_awaited_once_with(
        room_id=ctx.room_id,
        thread_id="$root:localhost",
        limit=HYDRATED_PROMPT_WINDOW_MESSAGES,
    )


@pytest.mark.asyncio
async def test_matrix_message_edit_happy_path() -> None:
    """Edit should update an existing message by target event ID."""
    tool = MatrixMessageTools()
    ctx = replace(_make_context(thread_id="$ctx-thread:localhost"), _matrix_reply_available=True)
    ctx.conversation_reader.latest_thread_event_id = AsyncMock(return_value="$latest")
    sent_content: dict[str, object] = {}

    async def _deliver_edit(
        _client: object,
        _room_id: str,
        content: dict[str, object],
        **_kwargs: object,
    ) -> DeliveredMatrixEvent:
        sent_content.update(content)
        return delivered_matrix_event("$edit_evt", content)

    with (
        patch(
            "mindroom.matrix.client_delivery.send_message_outcome",
            new=AsyncMock(side_effect=_deliver_edit),
        ),
        tool_runtime_context(ctx),
    ):
        payload = json.loads(await tool.matrix_message(action="edit", message="updated text", event_id="$target"))

    assert payload["status"] == "ok"
    assert payload["action"] == "edit"
    assert payload["edited_event_id"] == "$target"
    assert payload["event_id"] == "$edit_evt"
    relation = sent_content["m.relates_to"]
    assert relation == {"rel_type": "m.replace", "event_id": "$target"}
    replacement = sent_content["m.new_content"]
    assert isinstance(replacement, dict)
    assert replacement["body"] == "updated text"
    assert "m.relates_to" not in replacement
    ctx.conversation_reader.latest_thread_event_id.assert_not_awaited()
    ctx.conversation_reader.read_strict.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_edit_requires_target() -> None:
    """Edit action should require target event ID."""
    tool = MatrixMessageTools()
    ctx = _make_context()

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="edit", message="updated text"))

    assert payload["status"] == "error"
    assert "event_id is required for edit" in payload["message"]


@pytest.mark.asyncio
async def test_matrix_message_edit_requires_message() -> None:
    """Edit action should require non-empty replacement text."""
    tool = MatrixMessageTools()
    ctx = _make_context()

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="edit", event_id="$target", message="  "))

    assert payload["status"] == "error"
    assert "message is required for edit" in payload["message"]


@pytest.mark.asyncio
async def test_matrix_message_send_validates_non_empty_message() -> None:
    """Send should reject calls where both message and attachments are empty."""
    tool = MatrixMessageTools()
    ctx = _make_context()

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="send", message="  "))

    assert payload["status"] == "error"
    assert "Provide message, attachments, or both" in payload["message"]


@pytest.mark.asyncio
async def test_matrix_message_rejects_attachments_for_non_send_actions(tmp_path: Path) -> None:
    """Attachments should be accepted only by the send action."""
    tool = MatrixMessageTools()
    ctx = _make_context(storage_path=tmp_path)

    with tool_runtime_context(ctx):
        payload = json.loads(
            await tool.matrix_message(
                action="react",
                event_id="$target",
                attachments=["att_upload"],
            ),
        )

    assert payload["status"] == "error"
    assert "only supported for send" in payload["message"]


@pytest.mark.asyncio
async def test_matrix_message_rejects_missing_attachment_paths(tmp_path: Path) -> None:
    """Missing attachment paths must fail before sending."""
    tool = MatrixMessageTools(tool_output_workspace_root=tmp_path)
    ctx = _make_context(storage_path=tmp_path)

    with tool_runtime_context(ctx):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                attachments=["output.txt"],
            ),
        )

    assert payload["status"] == "error"
    assert "must be an existing file" in payload["message"]


@pytest.mark.asyncio
async def test_matrix_message_rejects_attachment_count_over_limit(tmp_path: Path) -> None:
    """Send should enforce a maximum attachment count per call."""
    tool = MatrixMessageTools()
    ctx = _make_context(storage_path=tmp_path)

    with tool_runtime_context(ctx):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                attachments=["att_over"] * 6,
            ),
        )

    assert payload["status"] == "error"
    assert "cannot exceed 5" in payload["message"]


@pytest.mark.asyncio
async def test_matrix_message_react_requires_target() -> None:
    """React action should validate that target event ID is provided."""
    tool = MatrixMessageTools()
    ctx = _make_context()

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="react", message="👍"))

    assert payload["status"] == "error"
    assert "event_id is required" in payload["message"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_matrix_message_explicit_room_target_requires_authorization() -> None:
    """Explicit room targeting should enforce authorization checks."""
    tool = MatrixMessageTools()
    ctx = _make_context()

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="send", message="hello", room_id="!other:localhost"))

    assert payload["status"] == "error"
    assert "Not authorized" in payload["message"]


@pytest.mark.asyncio
async def test_matrix_message_rate_limit_guardrail() -> None:
    """Tool should block rapid repeated actions in the same room context."""
    tool = MatrixMessageTools()
    ctx = _make_context()

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ),
        patch.object(MatrixMessageTools, "_RATE_LIMIT_MAX_ACTIONS", 1),
        patch.object(MatrixMessageTools, "_RATE_LIMIT_WINDOW_SECONDS", 60.0),
        tool_runtime_context(ctx),
    ):
        first = json.loads(await tool.matrix_message(action="send", message="first"))
        second = json.loads(await tool.matrix_message(action="send", message="second"))

    assert first["status"] == "ok"
    assert second["status"] == "error"
    assert "Rate limit exceeded" in second["message"]


@pytest.mark.asyncio
async def test_matrix_message_rate_limit_counts_attachments_weight(tmp_path: Path) -> None:
    """Rate limiting should charge one tick for message plus one per attachment."""
    tool = MatrixMessageTools()
    sample_file = tmp_path / "upload.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_weighted",
    )
    assert attachment is not None
    ctx = _make_context(storage_path=tmp_path, attachment_ids=("att_weighted",))

    with (
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$evt")),
        ),
        patch_send_file_outcome(),
        patch.object(MatrixMessageTools, "_RATE_LIMIT_MAX_ACTIONS", 2),
        patch.object(MatrixMessageTools, "_RATE_LIMIT_WINDOW_SECONDS", 60.0),
        tool_runtime_context(ctx),
    ):
        first = json.loads(
            await tool.matrix_message(
                action="send",
                message="first",
                attachments=["att_weighted"],
            ),
        )
        second = json.loads(await tool.matrix_message(action="send", message="second"))

    assert first["status"] == "ok"
    assert second["status"] == "error"
    assert "Rate limit exceeded" in second["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_id", [None, "$origin-thread:localhost"])
async def test_matrix_message_cross_room_send_does_not_inherit_context_thread(thread_id: str | None) -> None:
    """Authorized cross-room send should not inherit the origin room's thread."""
    tool = MatrixMessageTools()
    ctx = replace(_make_context(thread_id=thread_id), _matrix_reply_available=True)

    with (
        patch("mindroom.custom_tools.matrix_message.room_access_allowed", return_value=True),
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$sent")),
        ) as send,
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(action="send", message="hello", room_id="!other:localhost"),
        )

    assert payload["status"] == "ok"
    assert payload["thread_id"] is None
    assert "m.relates_to" not in send.await_args.args[2]


@pytest.mark.asyncio
async def test_matrix_message_cross_room_read_defaults_to_room_level() -> None:
    """Authorized cross-room read should not use the origin room's thread."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id="$origin-thread:localhost")
    response = MagicMock(spec=nio.RoomMessagesResponse)
    response.chunk = []
    ctx.client.room_messages.return_value = response

    with (
        patch("mindroom.custom_tools.matrix_message.room_access_allowed", return_value=True),
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(action="read", room_id="!other:localhost"),
        )

    assert payload["status"] == "ok"
    assert payload["action"] == "read"
    assert "thread_id" not in payload
    ctx.client.room_messages.assert_awaited_once()


@pytest.mark.asyncio
async def test_matrix_message_read_keeps_a_tool_only_reply_without_its_trace() -> None:
    """Even an edit with only tool display markers leaves a recognizable row without trace data."""
    tool = MatrixMessageTools()
    ctx = _make_context()
    trace = build_tool_trace_content([ToolTraceEntry(type="tool_call_completed", tool_name="shell")]) or {}
    body = "🔧 `shell` [1]"
    serve_conversation_reader(
        ctx.conversation_reader,
        [
            make_visible_message(
                event_id="$reply",
                sender="@mindroom_general:localhost",
                body=body,
                content={
                    "msgtype": "m.text",
                    "body": body,
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$reply"},
                    "m.new_content": {"body": body, "formatted_body": "<p>Tool marker</p>", **trace},
                },
            ),
        ],
    )

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(action="read"))

    [row] = payload["messages"]
    assert row["body"] == ""
    assert row["has_tool_trace"] is True
    assert "content" not in row


def _reply_with_a_separator_after_its_call() -> tuple[dict[str, object], dict[str, object]]:
    """Return a reply as its agent built it and as Matrix holds it, where reading drops the separator with the marker."""
    case = _case("a separator after a call and extra blank lines stay")
    return _sent(case), _wire(case)


@pytest.mark.asyncio
async def test_matrix_message_read_room_returns_the_same_text_for_both_trace_versions() -> None:
    """Room reads recognize agent markers in either wire format without replaying the trace or HTML."""
    marked, wire = _reply_with_a_separator_after_its_call()
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id=None)
    senders = ["@mindroom_general:localhost", "@alice:localhost"]

    async def read(content: dict[str, object]) -> list[dict[str, Any]]:
        events = [
            {
                "type": "m.room.message",
                "event_id": f"$m{at}",
                "sender": sender,
                "origin_server_ts": at,
                "content": content,
            }
            for at, sender in enumerate(senders)
        ]
        ctx.client.room_messages.return_value = nio.RoomMessagesResponse.from_dict(
            {"chunk": events[::-1], "start": "s", "end": "e"},
            ctx.room_id,
        )
        with tool_runtime_context(ctx):
            return json.loads(await tool.matrix_message(action="read", limit=5))["messages"]

    as_built, as_held = await read(marked), await read(wire)

    assert as_held[0] == as_built[0]
    assert [message["body"] for message in as_held] == ["After.", wire["body"]]
    assert as_held[0]["has_tool_trace"] is True
    assert all("content" not in row for row in [*as_built, *as_held])


@pytest.mark.asyncio
async def test_matrix_message_read_thread_is_the_same_for_a_reply_stored_as_matrix_got_it(
    journal_store: EventJournalStore,
) -> None:
    """A thread read returns the same compact row for either stored trace version."""
    marked, wire = _reply_with_a_separator_after_its_call()
    tool = MatrixMessageTools()
    ctx = _make_context()
    payloads = []
    for principal, content in (("marked", marked), ("wire", wire)):
        store = journal_store.principal(principal)
        # As sync stores it: the content Matrix holds, read from an agent.
        views = ingestion_timeline_views(
            room_id=ctx.room_id,
            source={
                "type": "m.room.message",
                "event_id": "$reply",
                "sender": "@mindroom_general:localhost",
                "origin_server_ts": 1,
                "content": content,
            },
            self_sender="@mindroom_other:localhost",
            provenance=nio.TimelineEventProvenance.LIVE,
        )
        assert views is not None
        assert views[1] is not None
        reply = replace(views[1], thread_id=ctx.thread_id)
        assert await store.install_hydrated_conversation(
            room_id=ctx.room_id,
            thread_id=ctx.thread_id,
            events=(reply,),
            complete=True,
            expected_membership_epoch=await store.membership_epoch(ctx.room_id),
        )
        page = await store.read_conversation(room_id=ctx.room_id, thread_id=ctx.thread_id, limit=10)
        ctx.conversation_reader.read.return_value = page
        ctx.conversation_reader.read_strict.return_value = page
        with tool_runtime_context(ctx):
            payloads.append(json.loads(await tool.matrix_message(action="read")))

    assert payloads[0] == payloads[1]
    [row] = payloads[1]["messages"]
    assert row["body"] == "After."
    assert row["has_tool_trace"] is True
    assert "content" not in row


@pytest.mark.asyncio
async def test_matrix_message_send_new_thread_with_title_pins_summary(
    thread_summary_baselines: _ThreadSummaryBaselines,
) -> None:
    """new_thread=True with title pins an initial manual thread summary and advances baselines."""
    tool = MatrixMessageTools()
    ctx = _make_context(thread_id="$ctx-thread:localhost")
    scope = GitHubPRScope("github", ctx.requester_id, ctx.agent_name, ctx.room_id, "$root", "1" * 64)
    ctx = replace(ctx, turn_restrictions=TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope))
    sent_events = ["$root_evt", "$title_evt"]
    ctx.client.room_send = AsyncMock(
        side_effect=[nio.RoomSendResponse(event_id, ctx.room_id) for event_id in sent_events],
    )
    with tool_runtime_context(ctx):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="Investigate deploy failure",
                new_thread=True,
                title="🚀 Deploy fix",
            ),
        )

    assert payload["status"] == "ok"
    assert ctx.conversation_reader.latest_thread_event_id.await_args_list == [
        call(room_id=ctx.room_id, thread_id=None, known_latest_thread_event_id=None),
    ]
    assert payload["event_id"] == "$root_evt"
    assert payload["thread_id"] == "$root_evt"
    assert payload["title"] == "🚀 Deploy fix"
    assert payload["title_event_id"] == "$title_evt"
    assert thread_summary_baselines.count(ctx.room_id, "$root_evt") == 1
    assert ctx.client.room_send.await_count == 2
    for sent in ctx.client.room_send.await_args_list:
        assert sent.kwargs["content"][TURN_RESTRICTIONS_KEY] == {"denied": [AUTOMATION_WRITE_CAPABILITY]}
    notice_content = ctx.client.room_send.await_args_list[1].kwargs["content"]
    assert notice_content["msgtype"] == "m.notice"
    assert notice_content["body"] == "🚀 Deploy fix"
    assert notice_content[SUPPRESS_PUSH_KEY] is True
    assert notice_content["m.relates_to"] == {
        "rel_type": "m.thread",
        "event_id": "$root_evt",
        "is_falling_back": True,
        "m.in_reply_to": {"event_id": "$root_evt"},
    }
    summary_meta = notice_content[THREAD_SUMMARY_CONTENT_KEY]
    assert summary_meta["pinned"] is True
    assert summary_meta["model"] == "manual"
    assert summary_meta["message_count"] == 1
    assert summary_meta["summary"] == "🚀 Deploy fix"


@pytest.mark.asyncio
async def test_matrix_message_send_new_thread_title_normalizes_markdown_and_handles_attachments_only(
    tmp_path: Path,
    thread_summary_baselines: _ThreadSummaryBaselines,
) -> None:
    """Title strips markdown/newlines, and attachments-only new threads count and link all uploaded files."""
    tool = MatrixMessageTools()
    first_file = tmp_path / "one.txt"
    second_file = tmp_path / "two.txt"
    first_file.write_text("one", encoding="utf-8")
    second_file.write_text("two", encoding="utf-8")
    assert register_local_attachment(tmp_path, first_file, kind="file", attachment_id="att_one") is not None
    assert register_local_attachment(tmp_path, second_file, kind="file", attachment_id="att_two") is not None
    ctx = _make_context(storage_path=tmp_path, attachment_ids=("att_one", "att_two"))
    ctx.client.room_send = AsyncMock(return_value=nio.RoomSendResponse("$title_evt", ctx.room_id))

    with (
        patch(
            "mindroom.custom_tools.attachments.send_file_message_outcome",
            new=AsyncMock(side_effect=[delivered_matrix_event("$att_evt_1"), delivered_matrix_event("$att_evt_2")]),
        ),
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                attachments=["att_one", "att_two"],
                new_thread=True,
                title="**Deploy** fix\nnow",
            ),
        )

    assert payload["status"] == "ok"
    assert payload["event_id"] == "$att_evt_1"
    assert payload["thread_id"] == "$att_evt_1"
    assert payload["attachment_event_ids"] == ["$att_evt_1", "$att_evt_2"]
    assert payload["title"] == "Deploy fix now"
    assert payload["title_event_id"] == "$title_evt"
    assert thread_summary_baselines.count(ctx.room_id, "$att_evt_1") == 2
    notice_content = ctx.client.room_send.await_args.kwargs["content"]
    assert notice_content[THREAD_SUMMARY_CONTENT_KEY]["message_count"] == 2
    assert notice_content[THREAD_SUMMARY_CONTENT_KEY]["summary"] == "Deploy fix now"
    assert notice_content["m.relates_to"]["event_id"] == "$att_evt_1"
    assert notice_content["m.relates_to"]["m.in_reply_to"] == {"event_id": "$att_evt_2"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    [
        ({"action": "read", "title": "Title"}, "title is only supported for send with new_thread=True."),
        (
            {"action": "edit", "event_id": "$e", "message": "x", "title": "Title"},
            "title is only supported for send with new_thread=True.",
        ),
        (
            {"action": "react", "event_id": "$e", "message": "👍", "title": "Title"},
            "title is only supported for send with new_thread=True.",
        ),
        (
            {"action": "send", "message": "hello", "new_thread": False, "title": "Title"},
            "title is only supported for send with new_thread=True.",
        ),
        (
            {"action": "send", "message": "hello", "new_thread": True, "title": "   "},
            "title must be a non-empty string.",
        ),
        (
            {"action": "send", "message": "hello", "new_thread": True, "title": "****"},
            "title must be a non-empty string.",
        ),
        (
            {"action": "send", "message": "hello", "new_thread": True, "title": "x" * 301},
            "title must be 300 characters or fewer after whitespace normalization.",
        ),
    ],
)
async def test_matrix_message_title_validation_rejects_before_sending(
    kwargs: dict[str, Any],
    expected_message: str,
) -> None:
    """Invalid title usage or text fails before any Matrix send."""
    tool = MatrixMessageTools()
    ctx = _make_context()

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.matrix_message(**kwargs))

    assert payload["status"] == "error"
    assert payload["message"] == expected_message
    ctx.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "summary_side_effect",
    [AsyncMock(return_value=None), AsyncMock(side_effect=RuntimeError("homeserver down"))],
    ids=["none", "exception"],
)
async def test_matrix_message_title_failure_keeps_delivered_root_ok(
    summary_side_effect: AsyncMock,
    thread_summary_baselines: _ThreadSummaryBaselines,
) -> None:
    """Title delivery failure degrades to a warning without losing the delivered root event."""
    tool = MatrixMessageTools()
    ctx = _make_context()
    ctx.client.room_send = AsyncMock(return_value=nio.RoomSendResponse("$root_evt", ctx.room_id))

    with (
        patch("mindroom.thread_summary.notices.send_thread_summary_notice", new=summary_side_effect),
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="Important report",
                new_thread=True,
                title="🚀 Deploy fix",
            ),
        )

    assert payload["status"] == "ok"
    assert payload["event_id"] == "$root_evt"
    assert payload["thread_id"] == "$root_evt"
    assert "title" not in payload
    assert "title_event_id" not in payload
    assert "Message sent, but failed to set thread title:" in payload["warning"]
    assert thread_summary_baselines.count(ctx.room_id, "$root_evt") == 0


@pytest.mark.asyncio
async def test_matrix_message_new_thread_title_skips_automatic_prompt_summary(
    thread_summary_baselines: _ThreadSummaryBaselines,
) -> None:
    """Setting an initial title via matrix_message prevents maybe_generate_prompt_summary from calling the LLM."""
    tool = MatrixMessageTools()
    ctx = _make_context()
    ctx.client.room_send = AsyncMock(
        side_effect=[
            nio.RoomSendResponse("$root_evt", ctx.room_id),
            nio.RoomSendResponse("$title_evt", ctx.room_id),
        ],
    )

    with tool_runtime_context(ctx):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="Investigate deploy failure",
                new_thread=True,
                title="🚀 Deploy fix",
            ),
        )

    assert payload["status"] == "ok"
    assert thread_summary_baselines.count(ctx.room_id, "$root_evt") == 1
    with patch.object(thread_summary_automatic, "generate_summary", new=AsyncMock()) as mock_generate:
        await thread_summary_automatic.maybe_generate_prompt_summary(
            ctx.client,
            ctx.room_id,
            "$root_evt",
            ctx.config,
            ctx.runtime_paths,
            prompt_event_ids=("$root_evt",),
            prompt="Investigate deploy failure",
            conversation_reader=ctx.conversation_reader,
            entity_name="general",
            membership_index=AgentReplyMembershipIndex(),
        )
    mock_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_send_new_thread_recipient_with_attachments_and_title(
    tmp_path: Path,
    thread_summary_baselines: _ThreadSummaryBaselines,
) -> None:
    """When recipient sends files before text, the title counts all events and links to the text event sent last."""
    tool = MatrixMessageTools()
    sample_file = tmp_path / "log.txt"
    sample_file.write_text("trace", encoding="utf-8")
    assert register_local_attachment(tmp_path, sample_file, kind="file", attachment_id="att_log") is not None
    ctx = _make_context(storage_path=tmp_path, attachment_ids=("att_log",))
    ctx.client.room_send = AsyncMock(
        side_effect=[
            nio.RoomSendResponse("$dispatch_evt", ctx.room_id),
            nio.RoomSendResponse("$title_evt", ctx.room_id),
        ],
    )

    with (
        patch_send_file_outcome("$att_root"),
        tool_runtime_context(ctx),
    ):
        payload = json.loads(
            await tool.matrix_message(
                action="send",
                message="Check this log",
                recipient="general",
                attachments=["att_log"],
                new_thread=True,
                title="Debug trace",
            ),
        )

    assert payload["status"] == "ok"
    assert payload["thread_id"] == "$att_root"
    assert payload["event_id"] == "$dispatch_evt"
    assert payload["title"] == "Debug trace"
    assert payload["title_event_id"] == "$title_evt"
    assert thread_summary_baselines.count(ctx.room_id, "$att_root") == 2
    notice_content = ctx.client.room_send.await_args_list[1].kwargs["content"]
    assert notice_content[THREAD_SUMMARY_CONTENT_KEY]["message_count"] == 2
    assert notice_content["m.relates_to"]["event_id"] == "$att_root"
    assert notice_content["m.relates_to"]["m.in_reply_to"] == {"event_id": "$dispatch_evt"}


@pytest.mark.asyncio
async def test_subagent_cannot_send_into_its_parent_conversation(
    tmp_path: Path,
) -> None:
    """Guard the canonical thread before rate limiting or delivering any text or attachment."""
    ctx = replace(
        _make_context(storage_path=tmp_path),
        _matrix_reply_available=True,
        relations=make_thread_reply_lookup("$nested", "$thread:localhost"),
    )
    config, owner, child = _prepared_child(ctx.runtime_paths)
    await start_child_turn(
        child,
        parent_run_id=None,
        config=config,
        runtime_paths=ctx.runtime_paths,
        caller_execution_identity=owner,
    )
    tool = MatrixMessageTools()
    with (
        patch("mindroom.custom_tools.matrix_message.room_access_allowed", return_value=True),
        patch(
            "mindroom.custom_tools.matrix_message.available_room_agents",
            return_value=[
                _MatrixRoomAgent(child.caller_agent_name, "@leader:localhost", "", "thread"),
                _MatrixRoomAgent("room_agent", "@room_agent:localhost", "", "room"),
            ],
        ),
        patch(
            "mindroom.custom_tools.matrix_conversation_operations.send_message_result",
            new=AsyncMock(side_effect=delivered_matrix_side_effect("$sent")),
        ) as send,
        tool_runtime_context(ctx),
    ):
        async with child_run_context(child, config=config, runtime_paths=ctx.runtime_paths):
            for args in (
                {"message": "note"},
                {"message": "note", "thread_id": "$thread:localhost"},
                {"message": "note", "thread_id": "$nested"},
                {"attachments": ["report.png"]},
                {"message": "note", "recipient": child.caller_agent_name},
            ):
                refused = json.loads(await tool.matrix_message(action="send", **args))
                assert refused["status"] == "error"
                assert "notify_parent" in refused["message"]
                assert "new_thread=True" in refused["message"]
            room = replace(ctx, target=MessageTarget.resolve(ctx.room_id, None, None))
            with tool_runtime_context(room):
                refused = json.loads(await tool.matrix_message(action="send", message="timeline"))
            assert "notify_parent" in refused["message"]
            child.workflow_run_id = "workflow"
            try:
                assert SubagentParentTools.build(enabled=True) is None
                refused = json.loads(await tool.matrix_message(action="send", message="workflow note"))
                assert "workflow_peers.send_peer_message" in refused["message"]
            finally:
                child.workflow_run_id = None
            assert not MatrixMessageTools._recent_actions
            send.assert_not_awaited()
            read = json.loads(await tool.matrix_message(action="read"))
            assert read["status"] == "ok"
            to_room = json.loads(
                await tool.matrix_message(action="send", message="room update", recipient="room_agent"),
            )
            assert to_room["status"] == "ok", to_room
            assert to_room["thread_id"] is None
            with tool_runtime_context(room):
                to_thread = json.loads(
                    await tool.matrix_message(action="send", message="start work", recipient=child.caller_agent_name),
                )
            assert to_thread["status"] == "ok", to_thread
            assert to_thread["thread_id"] == to_thread["event_id"]
            # The special reply fixture serves the same reply for every lookup; restore normal root resolution.
            with tool_runtime_context(replace(ctx, relations=make_relation_lookup())):
                for destination in ({"new_thread": True}, {"thread_id": "$other"}, {"room_id": "!other:localhost"}):
                    allowed = json.loads(await tool.matrix_message(action="send", message="allowed", **destination))
                    assert allowed["status"] == "ok", (destination, allowed)
        refused = json.loads(await tool.matrix_message(action="send", message="depth zero"))
        assert "normal response" in refused["message"]
        assert send.await_count == 5
