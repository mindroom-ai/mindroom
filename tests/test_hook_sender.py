"""Tests for hook-driven Matrix message sending."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest

from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.matrix import MindRoomUserConfig
from mindroom.config.models import ModelConfig
from mindroom.constants import (
    HOOK_MESSAGE_RECEIVED_DEPTH_KEY,
    ORIGINAL_SENDER_KEY,
    SOURCE_KIND_KEY,
    TURN_RESTRICTIONS_KEY,
)
from mindroom.conversation_resolver import MessageContext
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.history.types import HistoryScope
from mindroom.hooks.context import (
    AfterResponseContext,
    AgentLifecycleContext,
    ApprovalDecidedContext,
    ApprovalDecisionInfo,
    ApprovalRequestedContext,
    ApprovalRequestInfo,
    AuthoredTurnContext,
    BeforeResponseContext,
    CompactionHookContext,
    HookContext,
    MessageEnrichContext,
    MessageEnvelope,
    MessageReceivedContext,
    ResponseDraft,
    ResponseResult,
    ScheduleFiredContext,
    SystemEnrichContext,
)
from mindroom.hooks.decorators import hook
from mindroom.hooks.execution import emit
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.sender import build_hook_message_sender, send_hook_message
from mindroom.hooks.types import (
    EVENT_AGENT_STARTED,
    EVENT_APPROVAL_DECIDED,
    EVENT_APPROVAL_REQUESTED,
    EVENT_BOT_READY,
    EVENT_COMPACTION_AFTER,
    EVENT_MESSAGE_ENRICH,
    EVENT_MESSAGE_RECEIVED,
    EVENT_SCHEDULE_FIRED,
    EVENT_SYSTEM_ENRICH,
    EVENT_TURN_AUTHORED,
    ApprovalOutcome,
    EnrichmentItem,
    HookMessageSender,
)
from mindroom.hooks.types import HookMessageSender as SenderAlias
from mindroom.inbound_turn_normalizer import DispatchPayload
from mindroom.logging_config import get_logger
from mindroom.matrix.client_visible_messages import resolve_latest_visible_messages
from mindroom.matrix.identity import managed_account_key
from mindroom.matrix.provenance import stamped
from mindroom.matrix.state import MatrixState
from mindroom.matrix.users import INTERNAL_USER_ACCOUNT_KEY, AgentMatrixUser
from mindroom.message_target import MessageTarget
from mindroom.plugin_testing import load_plugin
from mindroom.requester_identity import mindroom_user_id
from mindroom.response_payload_preparation import DispatchPayloadInputs
from mindroom.run_metadata_keys import MATRIX_MESSAGE_TARGET_ENRICHMENT_KEY
from mindroom.scheduling.tasks import ScheduledWorkflow
from mindroom.turn_origin import TurnIntent
from mindroom.turn_policy import DispatchPlan, PreparedDispatch, ResponseAction
from mindroom.turn_record import TurnRecord
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, GitHubPRScope, TurnRestrictions
from mindroom.turns.dispatch import TurnDispatcher
from tests import test_plugin_testing as harness
from tests.access_schema_support import (
    refresh_memberships,
    with_current_room_member_access,
    with_responder_access,
)
from tests.bot_helpers import _hook_plugin as _plugin
from tests.bot_helpers import make_test_agent_bot
from tests.identity_helpers import entity_ids
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    runtime_paths_for,
    serve_media_from_download,
    test_runtime_paths,
)
from tests.support.common import TEST_PASSWORD
from tests.support.delivery import delivered_matrix_event
from tests.support.turn_deps import (
    install_runtime_journal_support,
    prepare_payload_via_seam,
    replace_turn_deps,
    replace_turn_policy_deps,
    unwrap_extracted_collaborator,
    wrap_extracted_collaborators,
)
from tests.support.turn_inputs import message_origin
from tests.turn_dispatch_helpers import dispatch_test_turn, make_test_turn

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.bot import AgentBot


def _config(tmp_path: Path) -> Config:
    runtime_paths = test_runtime_paths(tmp_path)
    return bind_runtime_paths(
        Config(
            agents={"code": AgentConfig(display_name="Code", rooms=["!room:localhost"])},
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        runtime_paths,
    )


@pytest.mark.asyncio
async def test_hook_send_formats_only_joined_agent_aliases(tmp_path: Path) -> None:
    """A hook may quote an off-room alias without resolving its identity or waking it."""
    config = _config(tmp_path)
    config.agents["hidden"] = AgentConfig(display_name="Hidden Personal Agent")
    paths = runtime_paths_for(config)
    ids = entity_ids(config, paths)
    room = nio.MatrixRoom("!room:localhost", ids["code"].full_id)
    room.add_member(ids["code"].full_id, None, None)
    client = make_matrix_client_mock()
    client.rooms = {room.room_id: room}
    send = AsyncMock(return_value=delivered_matrix_event("$hook"))
    with patch("mindroom.hooks.sender.send_matrix_message", send):
        assert (
            await send_hook_message(
                client,
                config,
                paths,
                room.room_id,
                "@code, not @hidden",
                None,
                "test",
                None,
                conversation_reader=make_conversation_reader_mock(),
            )
            == "$hook"
        )

    content = send.await_args.args[2]
    assert "@hidden" in content["body"]
    assert "Hidden Personal Agent" not in content["formatted_body"]
    assert ids["hidden"].full_id not in content["formatted_body"]
    assert content["m.mentions"] == {"user_ids": [ids["code"].full_id]}


def test_hooks_package_reexports_hook_message_sender() -> None:
    """The public hooks package should keep exporting HookMessageSender."""
    assert HookMessageSender is SenderAlias


def _message_received_context(
    tmp_path: Path,
    *,
    message_sender: HookMessageSender | None = None,
) -> MessageReceivedContext:
    config = _config(tmp_path)
    return MessageReceivedContext(
        event_name=EVENT_MESSAGE_RECEIVED,
        settings={},
        config=config,
        runtime_paths=runtime_paths_for(config),
        logger=get_logger("tests.hook_sender").bind(event_name=EVENT_MESSAGE_RECEIVED),
        correlation_id="corr-hook-send",
        envelope=MessageEnvelope(
            source_event_id="$event",
            target=MessageTarget.resolve("!room:localhost", None, "$event"),
            body="hello",
            attachment_ids=(),
            mentioned_agents=(),
            agent_name="code",
            origin=message_origin(sender_id="@user:localhost", requester_id="@user:localhost", source_kind="message"),
        ),
        message_sender=message_sender,
    )


def _synthetic_envelope(*, agent_name: str = "code") -> MessageEnvelope:
    """Return a first-hop synthetic envelope from a message:received relay."""
    return MessageEnvelope(
        source_event_id="$hook-event",
        target=MessageTarget.resolve(
            "!room:localhost",
            "$thread",
            "$hook-event",
        ),
        body="synthetic",
        attachment_ids=(),
        mentioned_agents=(agent_name,),
        agent_name=agent_name,
        hook_source="origin-plugin:message:received",
        message_received_depth=1,
        origin=message_origin(
            sender_id="@mindroom_router:localhost",
            requester_id="@user:localhost",
            source_kind="hook_dispatch",
        ),
    )


def _wired_bot(config: Config, agent_name: str) -> AgentBot:
    """Return a bot in ``config`` with a stand-in client and its turn collaborators wrapped for seam assertions."""
    bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(
            agent_name=agent_name,
            password=TEST_PASSWORD,
            display_name=agent_name.title(),
            user_id=f"@mindroom_{agent_name}:localhost",
        ),
        config=config,
        runtime_paths=runtime_paths_for(config),
    )
    bot.client = AsyncMock(spec=nio.AsyncClient)
    bot.client.rooms = {}
    install_runtime_journal_support(bot)
    wrap_extracted_collaborators(bot)
    replace_turn_policy_deps(
        bot,
        resolver=bot._conversation_resolver,
        response_runner=bot._response_runner,
        delivery_gateway=bot._delivery_gateway,
    )
    replace_turn_deps(
        bot,
        resolver=bot._conversation_resolver,
        normalizer=bot._inbound_turn_normalizer,
        turn_policy=bot._turn_policy,
        response_runner=bot._response_runner,
        delivery_gateway=bot._delivery_gateway,
        state_writer=bot._conversation_state_writer,
    )
    return bot


def _hook_bot(tmp_path: Path) -> AgentBot:
    """Return the router, under the default responder access."""
    return _wired_bot(_config(tmp_path), "router")


def _agent_bot(tmp_path: Path, *, agent_name: str = "code") -> AgentBot:
    """Return the ``agent_name`` bot in a config whose responders allow current-room members."""
    return _wired_bot(with_current_room_member_access(_config(tmp_path)), agent_name)


def _dispatch_context(bot: AgentBot) -> MessageContext:
    """Return a typed message context for dispatch-path tests."""
    return MessageContext(
        am_i_mentioned=True,
        is_thread=False,
        thread_id=None,
        thread_history=[],
        mentioned_agents=[bot.matrix_id],
        has_non_agent_mentions=False,
    )


def _prepared_text_event(event: nio.RoomMessageFormatted) -> PreparedIngress:
    """Return the typed normalizer result for one raw Matrix text event."""
    return PreparedIngress(
        sender=event.sender,
        event_id=event.event_id,
        body=event.body,
        source=event.source,
        server_timestamp=event.server_timestamp,
    )


@pytest.mark.asyncio
async def test_hook_context_send_message_without_bound_sender_returns_none(tmp_path: Path) -> None:
    """HookContext.send_message should fail closed when no sender is bound to the context."""
    config = _config(tmp_path)
    logger = MagicMock()
    context = HookContext(
        event_name=EVENT_MESSAGE_RECEIVED,
        plugin_name="test-plugin",
        settings={},
        config=config,
        runtime_paths=runtime_paths_for(config),
        logger=logger,
        correlation_id="corr-missing-sender",
    )

    result = await context.send_message("!room:localhost", "hello")

    assert result is None
    logger.warning.assert_called_once_with("send_message called but no sender registered")


@pytest.mark.asyncio
async def test_hook_context_send_message_supports_multiple_hook_sends(tmp_path: Path) -> None:
    """Multiple hooks should be able to send sequential messages through the bound sender."""
    sent_messages: list[tuple[str, str, str | None, str, dict[str, object] | None, bool]] = []

    async def sender(
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, object] | None,
        *,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
    ) -> str | None:
        del mentions, wake_mentioned
        sent_messages.append((room_id, body, thread_id, source_hook, extra_content, trigger_dispatch))
        return f"$event{len(sent_messages)}"

    @hook(EVENT_MESSAGE_RECEIVED, priority=10)
    async def first(ctx: MessageReceivedContext) -> None:
        event_id = await ctx.send_message(
            "!room:localhost",
            "first",
            thread_id="$thread",
            extra_content={"custom": 1},
        )
        assert event_id == "$event1"

    @hook(EVENT_MESSAGE_RECEIVED, priority=20)
    async def second(ctx: MessageReceivedContext) -> None:
        event_id = await ctx.send_message("!room:localhost", "second")
        assert event_id == "$event2"

    registry = HookRegistry.from_plugins([_plugin("hook-plugin", [first, second])])

    await emit(registry, EVENT_MESSAGE_RECEIVED, _message_received_context(tmp_path, message_sender=sender))

    assert sent_messages == [
        (
            "!room:localhost",
            "first",
            "$thread",
            "hook-plugin:message:received",
            {
                "custom": 1,
                ORIGINAL_SENDER_KEY: "@user:localhost",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
            False,
        ),
        (
            "!room:localhost",
            "second",
            None,
            "hook-plugin:message:received",
            {
                ORIGINAL_SENDER_KEY: "@user:localhost",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
            False,
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("context_kind", ["enrich", "before", "after"])
@pytest.mark.parametrize(
    ("envelope_kind", "expected_depth"),
    [("synthetic", 2), ("message", 1)],
)
async def test_downstream_hook_dispatch_sends_one_hop_past_the_envelopes_message_received_depth(
    tmp_path: Path,
    context_kind: str,
    envelope_kind: str,
    expected_depth: int,
) -> None:
    """Downstream hook dispatch advances an existing synthetic message:received chain, or starts one at depth one."""
    sent_messages: list[dict[str, object] | None] = []

    async def sender(
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, object] | None,
        *,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
    ) -> str | None:
        del room_id, body, thread_id, source_hook, trigger_dispatch, mentions, wake_mentioned
        sent_messages.append(extra_content)
        return "$event"

    config = _config(tmp_path)
    base_kwargs = {
        "plugin_name": "downstream-plugin",
        "settings": {},
        "config": config,
        "runtime_paths": runtime_paths_for(config),
        "logger": get_logger("tests.hook_sender").bind(event_name="test"),
        "correlation_id": "corr-depth",
        "message_sender": sender,
    }
    envelope = _synthetic_envelope() if envelope_kind == "synthetic" else _message_received_context(tmp_path).envelope
    if context_kind == "enrich":
        context = MessageEnrichContext(
            event_name="message:enrich",
            envelope=envelope,
            target_entity_name="code",
            target_member_names=None,
            **base_kwargs,
        )
    elif context_kind == "before":
        context = BeforeResponseContext(
            event_name="message:before_response",
            draft=ResponseDraft(
                response_text="hello",
                response_kind="ai",
                tool_trace=None,
                extra_content=None,
                envelope=envelope,
            ),
            **base_kwargs,
        )
    else:
        context = AfterResponseContext(
            event_name="message:after_response",
            result=ResponseResult(
                response_text="hello",
                response_event_id="$response",
                delivery_kind="sent",
                response_kind="ai",
                envelope=envelope,
            ),
            **base_kwargs,
        )

    event_id = await context.send_message("!room:localhost", "follow-up", trigger_dispatch=True)

    assert event_id == "$event"
    assert sent_messages == [
        {
            "com.mindroom.original_sender": "@user:localhost",
            HOOK_MESSAGE_RECEIVED_DEPTH_KEY: expected_depth,
        },
    ]


@pytest.mark.asyncio
async def test_envelope_hook_sends_derived_denials_without_extending_sender_signature(tmp_path: Path) -> None:
    """A real bound sender turns the envelope's denials into outbound provenance without forwarding PR scope."""
    context = _message_received_context(tmp_path)
    envelope = context.envelope
    scope = GitHubPRScope("source", envelope.requester_id, "code", envelope.room_id, None, "1" * 64)
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope)
    context.envelope = replace(envelope, origin=replace(envelope.origin, restrictions=restrictions))
    context.message_sender = build_hook_message_sender(
        make_matrix_client_mock(),
        context.config,
        context.runtime_paths,
        conversation_reader=make_conversation_reader_mock(),
    )
    send = AsyncMock(return_value=delivered_matrix_event("$hook"))
    with patch("mindroom.hooks.sender.send_matrix_message", send):
        assert await context.send_message(envelope.room_id, "continue", trigger_dispatch=True) == "$hook"
    wire = stamped(send.await_args.args[2], send.await_args.kwargs["provenance"])
    assert wire[TURN_RESTRICTIONS_KEY] == restrictions.derived().to_dict()
    assert wire[ORIGINAL_SENDER_KEY] == envelope.requester_id


@pytest.mark.asyncio
async def test_hook_send_cannot_override_context_requester(tmp_path: Path) -> None:
    """A message's intrinsic requester wins over extra content and cannot be overridden explicitly."""
    sender = AsyncMock(return_value="$hook")
    ctx = _message_received_context(tmp_path, message_sender=sender)
    room_id, requester = ctx.envelope.room_id, ctx.envelope.requester_id
    extra = {ORIGINAL_SENDER_KEY: "@different:localhost"}

    with pytest.raises(ValueError, match="Cannot override hook context requester_id"):
        await ctx.send_message(room_id, "continue", requester_id=extra[ORIGINAL_SENDER_KEY])
    sender.assert_not_awaited()
    assert await ctx.send_message(room_id, "continue", requester_id=requester, extra_content=extra) == "$hook"
    assert sender.await_args.args[4][ORIGINAL_SENDER_KEY] == requester
    assert extra == {ORIGINAL_SENDER_KEY: "@different:localhost"}


@pytest.mark.asyncio
async def test_authored_hook_edit_and_dispatch_pin_the_admitted_requester(tmp_path: Path) -> None:
    """Both wire layers keep the admitted human after an alias change, and explicit overrides cannot redirect it."""
    requester, alias, other = harness.ALICE, "@bridge:example.org", "@other:example.org"
    config = {**harness.CONFIG, "authorization": {"aliases": {requester: [alias]}}}
    capture = AsyncMock(return_value=(True, None))
    with (
        load_plugin(harness.EXAMPLE, tmp_path, config=config, settings=harness.SETTINGS) as plugin,
        patch("mindroom.plugin_testing.emit_authored_turn", capture),
    ):
        plugin.add_room(harness.ROOM, members={alias: "Bridge"})
        await plugin.fire(EVENT_TURN_AUTHORED, agent="helper", sender=alias, room=harness.ROOM, body="hello")
        capture.assert_awaited_once()
        ctx = capture.await_args.args[1]
        assert isinstance(ctx, AuthoredTurnContext)
        assert ctx.turn.author_id == alias
        ctx.config.authorization.aliases = {other: [alias]}
        ctx.message_sender = build_hook_message_sender(
            make_matrix_client_mock(),
            ctx.config,
            ctx.runtime_paths,
            conversation_reader=make_conversation_reader_mock(),
        )
        send = AsyncMock(return_value=delivered_matrix_event("$hook"))
        extra = {
            ORIGINAL_SENDER_KEY: other,
            "m.new_content": {"body": "updated", ORIGINAL_SENDER_KEY: alias},
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$old"},
        }
        with patch("mindroom.hooks.sender.send_matrix_message", send):
            assert await ctx.send_message(harness.ROOM, "Notice", extra_content=extra) == "$hook"
            assert (
                await ctx.send_message(
                    harness.ROOM,
                    "Follow-up",
                    requester_id=requester,
                    trigger_dispatch=True,
                    extra_content=extra,
                )
                == "$hook"
            )
            for invalid in (alias, other):
                with pytest.raises(ValueError, match="Cannot override hook context requester_id"):
                    await ctx.send_message(harness.ROOM, "Wrong requester", requester_id=invalid, trigger_dispatch=True)

        assert send.await_count == 2
        for call, source_kind in zip(send.await_args_list, ("hook", "hook_dispatch"), strict=True):
            wire = stamped(call.args[2], call.kwargs["provenance"])
            assert wire[SOURCE_KIND_KEY] == source_kind
            assert wire[ORIGINAL_SENDER_KEY] == wire["m.new_content"][ORIGINAL_SENDER_KEY] == requester


@pytest.mark.asyncio
@pytest.mark.parametrize("read_only", [False, True], ids=["dict", "mapping-proxy"])
@pytest.mark.parametrize("has_requester", [True, False], ids=["intrinsic-requester", "no-requester"])
async def test_hook_edit_cannot_spoof_requester_in_replacement_content(
    tmp_path: Path,
    read_only: bool,
    has_requester: bool,
) -> None:
    """The sent edit and the folded visible message both use only the hook's effective requester."""
    message_context = _message_received_context(tmp_path)
    room_id = message_context.envelope.room_id
    requester = message_context.envelope.requester_id if has_requester else None
    ctx = (
        message_context
        if has_requester
        else HookContext(EVENT_AGENT_STARTED, message_context.config, message_context.runtime_paths, "hook-edit")
    )
    client = make_matrix_client_mock()
    ctx.message_sender = build_hook_message_sender(
        client,
        ctx.config,
        ctx.runtime_paths,
        conversation_reader=make_conversation_reader_mock(),
    )
    forged = "@different:localhost"
    replacement = {"body": "updated", "msgtype": "m.text", ORIGINAL_SENDER_KEY: forged}
    extra = {
        ORIGINAL_SENDER_KEY: forged,
        "m.new_content": MappingProxyType(replacement) if read_only else replacement,
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
    }
    send = AsyncMock(return_value=delivered_matrix_event("$edit"))
    with patch("mindroom.hooks.sender.send_matrix_message", send):
        assert await ctx.send_message(room_id, "* updated", extra_content=extra) == "$edit"
    assert isinstance(send.await_args.args[2]["m.new_content"], dict)
    wire = stamped(send.await_args.args[2], send.await_args.kwargs["provenance"])
    matrix_sender = "@mindroom_code:localhost"
    edit = nio.RoomMessageText.from_dict(
        {"event_id": "$edit", "sender": matrix_sender, "origin_server_ts": 100, "content": wire},
    )
    visible = await resolve_latest_visible_messages([edit], client, trusted_sender_ids={matrix_sender})
    assert visible["$original"].body == "updated"
    for layer in (wire, wire["m.new_content"], visible["$original"].content):
        if requester is None:
            assert ORIGINAL_SENDER_KEY not in layer
        else:
            assert layer[ORIGINAL_SENDER_KEY] == requester
    assert extra[ORIGINAL_SENDER_KEY] == forged
    assert replacement[ORIGINAL_SENDER_KEY] == forged


@pytest.mark.asyncio
async def test_compaction_and_approval_hooks_preserve_their_intrinsic_requesters(tmp_path: Path) -> None:
    """Compaction carries the turn requester; approvals carry the requester or decision actor."""
    config = _config(tmp_path)
    room_id, requester = "!room:localhost", "@requester:localhost"
    common: dict[str, Any] = {
        "config": config,
        "runtime_paths": runtime_paths_for(config),
        "correlation_id": "hook-send",
        "agent_name": "code",
        "room_id": room_id,
        "thread_id": None,
    }
    contexts = (
        CompactionHookContext(
            event_name=EVENT_COMPACTION_AFTER,
            scope=HistoryScope(kind="agent", scope_id="code"),
            transcript=(),
            session_id="session",
            token_count_before=500,
            token_count_after=120,
            compaction_summary="Summary",
            requester_id=requester,
            **common,
        ),
        ApprovalRequestedContext(
            event_name=EVENT_APPROVAL_REQUESTED,
            approval=ApprovalRequestInfo(
                approval_id="approval",
                card_event_id="$card",
                tool_name="test_tool",
                requester_id=requester,
                arguments_preview="{}",
                arguments_truncated=False,
                approvable=True,
                auto_approve_minutes=(),
                expires_at=datetime(2030, 1, 1, tzinfo=UTC),
            ),
            **common,
        ),
        ApprovalDecidedContext(
            event_name=EVENT_APPROVAL_DECIDED,
            decision=ApprovalDecisionInfo(
                approval_id="approval",
                card_event_id="$card",
                tool_name="test_tool",
                outcome=ApprovalOutcome.APPROVED,
                reason=None,
                decided_by=requester,
                created_timed_grant=False,
            ),
            **common,
        ),
    )

    for ctx in contexts:
        sender = AsyncMock(return_value="$hook")
        ctx.message_sender = sender
        with pytest.raises(ValueError, match="Cannot override hook context requester_id"):
            await ctx.send_message(room_id, "continue", requester_id="@different:localhost")
        sender.assert_not_awaited()
        for override in (None, requester):
            assert await ctx.send_message(room_id, "continue", requester_id=override) == "$hook"
            assert sender.await_args.args[4][ORIGINAL_SENDER_KEY] == requester


@pytest.mark.asyncio
@pytest.mark.parametrize("requester", [42, "code", "@:localhost", "@a:invalid domain", "@mindroom_code:localhost"])
async def test_requesterless_hook_rejects_invalid_and_managed_requesters(tmp_path: Path, requester: object) -> None:
    """Explicit requesters must be valid Matrix users and not managed, even if listed as a bot account."""
    config = _config(tmp_path)
    config.bot_accounts = ["@mindroom_code:localhost"]
    sender = AsyncMock()
    ctx = HookContext(EVENT_AGENT_STARTED, config, runtime_paths_for(config), "requester", message_sender=sender)

    with pytest.raises(ValueError, match="requester_id must"):
        await ctx.send_message("!room:localhost", "resume", requester_id=cast("str", requester))
    sender.assert_not_awaited()


@pytest.mark.asyncio
async def test_requesterless_hook_rejects_persisted_retired_managed_account(tmp_path: Path) -> None:
    """Removing a bot from config does not let a startup hook act for it as if it were human."""
    config = _config(tmp_path)
    paths = runtime_paths_for(config)
    state = MatrixState.load(runtime_paths=paths)
    state.add_account(managed_account_key("retired"), "former_builder", TEST_PASSWORD, domain="localhost")
    save_matrix_state(state, paths)
    room_id = "!room:localhost"
    sender = AsyncMock()
    ctx = AgentLifecycleContext(
        EVENT_BOT_READY,
        config,
        paths,
        "restart",
        entity_name="code",
        entity_type="agent",
        rooms=(room_id,),
        matrix_user_id="@mindroom_code:localhost",
        message_sender=sender,
    )

    with pytest.raises(ValueError, match="not a managed MindRoom account"):
        await ctx.send_message(room_id, "resume", requester_id="@former_builder:localhost", trigger_dispatch=True)
    sender.assert_not_called()


@pytest.mark.asyncio
async def test_requesterless_hook_only_uses_internal_account_as_implicit_dispatch_fallback(tmp_path: Path) -> None:
    """A plain send drops original_sender, and only implicit dispatch can inherit the internal user."""
    config = _config(tmp_path)
    config.mindroom_user = MindRoomUserConfig()
    paths = runtime_paths_for(config)
    state = MatrixState.load(runtime_paths=paths)
    state.add_account(INTERNAL_USER_ACCOUNT_KEY, config.mindroom_user.username, TEST_PASSWORD, domain="localhost")
    save_matrix_state(state, paths)
    internal = mindroom_user_id(config, paths)
    assert internal is not None
    config.bot_accounts = [internal]
    sender = AsyncMock()
    ctx = HookContext(EVENT_AGENT_STARTED, config, paths, "requester", message_sender=sender)
    extra = {ORIGINAL_SENDER_KEY: "@forged:localhost"}

    with pytest.raises(ValueError, match="requester_id must identify a human or configured bot account"):
        await ctx.send_message("!room:localhost", "resume", requester_id=internal)
    await ctx.send_message("!room:localhost", "notice", extra_content=extra)
    assert ORIGINAL_SENDER_KEY not in sender.await_args.args[4]
    await ctx.send_message("!room:localhost", "resume", extra_content=extra, trigger_dispatch=True)
    assert sender.await_args.args[4][ORIGINAL_SENDER_KEY] == internal


@pytest.mark.asyncio
async def test_schedule_hook_forwards_explicit_bot_requester_and_inherits_thread(tmp_path: Path) -> None:
    """An unowned schedule can send for a configured bot without forfeiting the schedule's default thread."""
    config, sender = _config(tmp_path), AsyncMock(return_value="$hook")
    requester = "@bridge:localhost"
    config.bot_accounts = [requester]
    ctx = ScheduleFiredContext(
        EVENT_SCHEDULE_FIRED,
        config,
        runtime_paths_for(config),
        "schedule",
        task_id="once",
        workflow=ScheduledWorkflow(schedule_type="once", message="resume", description="resume"),
        room_id="!room:localhost",
        thread_id="$thread",
        created_by=None,
        message_text="resume",
        message_sender=sender,
    )

    assert await ctx.send_message(ctx.room_id, ctx.message_text, requester_id=requester) == "$hook"
    assert sender.await_args.args[2] == "$thread"
    assert sender.await_args.args[4][ORIGINAL_SENDER_KEY] == requester
    ctx.created_by = "@creator:localhost"
    with pytest.raises(ValueError, match="Cannot override hook context requester_id"):
        await ctx.send_message(ctx.room_id, ctx.message_text, requester_id=requester)


@pytest.mark.asyncio
async def test_hook_send_message_failure_does_not_crash_later_hooks(tmp_path: Path) -> None:
    """Sender failures should be isolated by normal hook execution error handling."""

    async def failing_sender(
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, object] | None,
        *,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
    ) -> str | None:
        del room_id, body, thread_id, source_hook, extra_content, trigger_dispatch, mentions, wake_mentioned
        msg = "boom"
        raise RuntimeError(msg)

    @hook(EVENT_MESSAGE_RECEIVED, priority=10)
    async def first(ctx: MessageReceivedContext) -> None:
        await ctx.send_message("!room:localhost", "first")

    @hook(EVENT_MESSAGE_RECEIVED, priority=20)
    async def second(ctx: MessageReceivedContext) -> None:
        ctx.suppress = True

    registry = HookRegistry.from_plugins([_plugin("hook-plugin", [first, second])])
    context = _message_received_context(tmp_path, message_sender=failing_sender)

    await emit(registry, EVENT_MESSAGE_RECEIVED, context)

    assert context.suppress is True


@pytest.mark.asyncio
async def test_prepare_dispatch_skips_hook_reemission_but_keeps_hook_dispatch(tmp_path: Path) -> None:
    """Hook-originated messages should not immediately re-run the source plugin's message:received hooks."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$hook-originated",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "automation",
                "m.mentions": {"user_ids": ["@mindroom_code:localhost"]},
                SOURCE_KIND_KEY: "hook",
                "com.mindroom.hook_source": "hook-plugin:message:received",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
        },
    )
    hook_calls: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def received(_ctx: MessageReceivedContext) -> None:
        hook_calls.append("called")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("hook-plugin", [received])])
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=_dispatch_context(bot),
    )
    turn_store = unwrap_extracted_collaborator(bot._turn_store)
    turn_store.record_turn = AsyncMock()

    dispatch = await bot._turn_dispatcher._prepare_dispatch(
        make_test_turn(
            room,
            event,
            facts=bot._ingress_validator.classify(event, room_id=room.room_id),
            handled_turn=TurnRecord.create([event.event_id]),
        ),
    )

    assert dispatch is not None
    assert hook_calls == []
    assert dispatch.requester_user_id == "@mindroom_router:localhost"
    assert dispatch.envelope.source_kind == "hook"
    assert dispatch.envelope.hook_source == "hook-plugin:message:received"
    assert dispatch.envelope.message_received_depth == 1
    assert dispatch.envelope.mentioned_agents == ("code",)
    turn_store.record_turn.assert_not_called()


@pytest.mark.asyncio
async def test_prepare_dispatch_builds_target_via_conversation_resolver(tmp_path: Path) -> None:
    """Dispatch preparation should route target construction through the resolver owner."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$threaded-event",
            "sender": "@user:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "hello",
                "m.relates_to": {
                    "event_id": "$thread-root",
                    "rel_type": "m.thread",
                },
            },
        },
    )
    context = MessageContext(
        am_i_mentioned=True,
        is_thread=True,
        thread_id="$thread-root",
        thread_history=[],
        mentioned_agents=[bot.matrix_id],
        has_non_agent_mentions=False,
    )
    expected_target = MessageTarget.resolve(
        room_id=room.room_id,
        thread_id="$thread-root",
        reply_to_event_id=event.event_id,
        thread_start_root_event_id="$thread-root",
    )
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(return_value=context)

    with patch.object(
        unwrap_extracted_collaborator(bot._conversation_resolver),
        "build_message_target",
        return_value=expected_target,
    ) as mock_build_message_target:
        dispatch = await bot._turn_dispatcher._prepare_dispatch(
            make_test_turn(
                room,
                event,
                facts=bot._ingress_validator.classify(event, room_id=room.room_id),
                handled_turn=TurnRecord.create([event.event_id]),
            ),
        )

    assert dispatch is not None
    mock_build_message_target.assert_called_once_with(
        room_id=room.room_id,
        thread_id="$thread-root",
        reply_to_event_id=event.event_id,
        event_source=event.source,
    )
    assert dispatch.target == expected_target


@pytest.mark.asyncio
async def test_prepare_dispatch_uses_trusted_router_context_for_router_relays(tmp_path: Path) -> None:
    """Router relays should skip the expensive dispatch context read during preparation."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$router-relay",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "@mindroom_code:localhost please check this thread",
                ORIGINAL_SENDER_KEY: "@user:localhost",
                SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                "m.relates_to": {
                    "event_id": "$thread-root",
                    "rel_type": "m.thread",
                },
            },
        },
    )
    trusted_context = MessageContext(
        am_i_mentioned=True,
        is_thread=True,
        thread_id="$thread-root",
        thread_history=[],
        mentioned_agents=[bot.matrix_id],
        has_non_agent_mentions=False,
        requires_model_history_refresh=True,
    )
    bot._conversation_resolver.extract_trusted_router_relay_context = AsyncMock(
        return_value=trusted_context,
    )
    bot._conversation_resolver.extract_dispatch_context = AsyncMock()

    turn = make_test_turn(
        room,
        event,
        facts=replace(
            bot._ingress_validator.classify(event, room_id=room.room_id),
            source_kind="trusted_internal_relay",
        ),
        handled_turn=TurnRecord.create([event.event_id]),
    )
    dispatch = await bot._turn_dispatcher._prepare_dispatch(turn)

    assert dispatch is not None
    assert dispatch.context is trusted_context
    assert dispatch.envelope.origin is not None
    assert dispatch.envelope.origin.intent == TurnIntent.ROUTER_HANDOFF
    assert dispatch.envelope.origin.trust.value == "trusted_user_relay"
    bot._conversation_resolver.extract_trusted_router_relay_context.assert_awaited_once_with(
        room,
        turn.event,
        thread_id="$thread-root",
        payload_metadata=turn.payload,
    )
    bot._conversation_resolver.extract_dispatch_context.assert_not_called()


@pytest.mark.asyncio
async def test_prepare_dispatch_does_not_invent_thread_for_room_level_relay(tmp_path: Path) -> None:
    """A room-level router relay starts a thread for its answer but has no thread context to read."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$router-relay-room",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "@mindroom_code:localhost please help",
                ORIGINAL_SENDER_KEY: "@user:localhost",
                SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            },
        },
    )
    turn = make_test_turn(
        room,
        event,
        facts=replace(
            bot._ingress_validator.classify(event, room_id=room.room_id),
            source_kind="trusted_internal_relay",
        ),
        handled_turn=TurnRecord.create([event.event_id]),
    )

    prepared = await bot._turn_dispatcher._prepare_dispatch(turn)

    assert prepared is not None
    context = prepared.context
    assert prepared.target.resolved_thread_id == event.event_id
    assert context.is_thread is False
    assert context.thread_id is None
    assert list(context.thread_history) == []
    assert context.requires_model_history_refresh is False


@pytest.mark.asyncio
async def test_prepare_dispatch_keeps_standard_context_for_non_router_internal_relays(tmp_path: Path) -> None:
    """Non-router internal relays should keep using the standard dispatch context path."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$agent-relay",
            "sender": "@mindroom_code:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "@mindroom_code:localhost internal follow-up",
                ORIGINAL_SENDER_KEY: "@user:localhost",
            },
        },
    )
    standard_context = _dispatch_context(bot)
    bot._conversation_resolver.extract_trusted_router_relay_context = AsyncMock()
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=standard_context,
    )

    turn = make_test_turn(
        room,
        event,
        facts=replace(
            bot._ingress_validator.classify(event, room_id=room.room_id),
            source_kind="trusted_internal_relay",
        ),
        handled_turn=TurnRecord.create([event.event_id]),
    )
    dispatch = await bot._turn_dispatcher._prepare_dispatch(turn)

    assert dispatch is not None
    assert dispatch.context is standard_context
    bot._conversation_resolver.extract_dispatch_context.assert_awaited_once_with(
        room,
        turn.event,
        thread_id=None,
        payload_metadata=turn.payload,
        requester_id="@mindroom_code:localhost",
    )
    bot._conversation_resolver.extract_trusted_router_relay_context.assert_not_called()


@pytest.mark.asyncio
async def test_dispatch_text_message_continues_for_hook_originated_mentions(tmp_path: Path) -> None:
    """Hook-originated messages should continue into normal agent dispatch resolution."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$hook-originated",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "@mindroom_code:localhost automation",
                SOURCE_KIND_KEY: "hook",
                "com.mindroom.hook_source": "hook-plugin:message:received",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
        },
    )
    hook_calls: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def received(_ctx: MessageReceivedContext) -> None:
        hook_calls.append("called")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("hook-plugin", [received])])
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=_dispatch_context(bot),
    )
    bot._turn_policy.plan_turn = AsyncMock(return_value=DispatchPlan(kind="ignore"))

    await dispatch_test_turn(
        bot._turn_dispatcher,
        room,
        event,
        facts=bot._ingress_validator.classify(event, room_id=room.room_id),
    )

    bot._turn_policy.plan_turn.assert_awaited_once()
    dispatch = bot._turn_policy.plan_turn.await_args.args[1]
    assert dispatch.envelope.source_kind == "hook"
    assert dispatch.envelope.message_received_depth == 1
    assert dispatch.envelope.mentioned_agents == ("code",)
    assert hook_calls == []


@pytest.mark.asyncio
async def test_apply_message_enrichment_preserves_hook_chain_metadata(tmp_path: Path) -> None:
    """message:enrich setup should keep hook provenance and synthetic depth intact."""
    bot = _agent_bot(tmp_path)
    dispatch = PreparedDispatch(
        requester_user_id="@user:localhost",
        context=_dispatch_context(bot),
        target=MessageTarget.resolve("!room:localhost", "$thread", "$hook-event"),
        correlation_id="corr-enrich",
        envelope=_synthetic_envelope(),
    )

    prepared = await bot._ingress_hook_runner.apply_message_enrichment(
        dispatch,
        DispatchPayload(prompt="hello"),
        target_entity_name="code",
        target_member_names=None,
        turn_id="turn-1",
    )

    assert prepared.envelope.hook_source == "origin-plugin:message:received"
    assert prepared.envelope.message_received_depth == 1


@pytest.mark.asyncio
async def test_transient_message_enrichment_stays_out_of_the_prompt_text(tmp_path: Path) -> None:
    """A ``persist=False`` item stays out of the prompt text and goes into the turn's transient enrichment."""
    bot = _agent_bot(tmp_path)
    dispatch = PreparedDispatch(
        requester_user_id="@user:localhost",
        context=_dispatch_context(bot),
        target=MessageTarget.resolve("!room:localhost", "$thread", "$hook-event"),
        correlation_id="corr-enrich",
        envelope=_synthetic_envelope(),
    )

    @hook(EVENT_MESSAGE_ENRICH)
    async def message_enrich(context: MessageEnrichContext) -> None:
        context.add_metadata("profile", "persisted profile")
        context.add_metadata("location", "current location", persist=False)

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
        [_plugin("enrich-plugin", [message_enrich])],
    )

    prepared = await bot._ingress_hook_runner.apply_message_enrichment(
        dispatch,
        DispatchPayload(prompt="hello"),
        target_entity_name="code",
        target_member_names=None,
        turn_id="turn-1",
    )

    assert "persisted profile" in (prepared.payload.model_prompt or "")
    assert "current location" not in (prepared.payload.model_prompt or "")
    assert prepared.transient_enrichment_items == (
        EnrichmentItem(key="location", text="current location", persist=False),
    )


@pytest.mark.asyncio
async def test_runtime_matrix_target_key_is_rejected_from_all_hook_enrichment_lanes(tmp_path: Path) -> None:
    """Hooks cannot persist or inject the runtime-owned Matrix target key."""
    bot = _agent_bot(tmp_path)
    dispatch = PreparedDispatch(
        requester_user_id="@user:localhost",
        context=_dispatch_context(bot),
        target=MessageTarget.resolve("!room:localhost", "$thread", "$hook-event"),
        correlation_id="corr-enrich",
        envelope=_synthetic_envelope(),
    )

    @hook(EVENT_MESSAGE_ENRICH)
    async def message_enrich(context: MessageEnrichContext) -> None:
        context.add_metadata(MATRIX_MESSAGE_TARGET_ENRICHMENT_KEY, "fake persisted target")
        context.add_metadata(MATRIX_MESSAGE_TARGET_ENRICHMENT_KEY, "fake transient target", persist=False)

    @hook(EVENT_SYSTEM_ENRICH)
    async def system_enrich(context: SystemEnrichContext) -> None:
        context.add_instruction(MATRIX_MESSAGE_TARGET_ENRICHMENT_KEY, "fake system target")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
        [_plugin("enrich-plugin", [message_enrich, system_enrich])],
    )

    prepared = await bot._ingress_hook_runner.apply_message_enrichment(
        dispatch,
        DispatchPayload(prompt="hello"),
        target_entity_name="code",
        target_member_names=None,
        turn_id="turn-1",
    )
    system_items = await bot._ingress_hook_runner.apply_system_enrichment(
        prepared.envelope,
        correlation_id=dispatch.correlation_id,
        target_entity_name="code",
        target_member_names=None,
        turn_id="turn-1",
    )

    assert prepared.payload.model_prompt is None
    assert prepared.transient_enrichment_items == ()
    assert system_items == []


@pytest.mark.asyncio
async def test_payload_enrichment_timing_reports_hook_counts(tmp_path: Path) -> None:
    """Payload enrichment timing should report registered hooks and collected item counts."""
    bot = _agent_bot(tmp_path)
    dispatch = PreparedDispatch(
        requester_user_id="@user:localhost",
        context=_dispatch_context(bot),
        target=MessageTarget.resolve("!room:localhost", "$thread", "$hook-event"),
        correlation_id="corr-enrich-timing",
        envelope=_synthetic_envelope(),
    )

    @hook(EVENT_MESSAGE_ENRICH)
    async def message_enrich(context: MessageEnrichContext) -> None:
        context.add_metadata("message-context", "message enrichment")

    @hook(EVENT_SYSTEM_ENRICH)
    async def system_enrich(context: SystemEnrichContext) -> None:
        context.add_instruction("system-context", "system enrichment")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
        [_plugin("enrich-plugin", [message_enrich, system_enrich])],
    )

    with patch("mindroom.hooks.ingress.emit_elapsed_timing") as mock_emit:
        prepared = await bot._ingress_hook_runner.apply_message_enrichment(
            dispatch,
            DispatchPayload(prompt="hello"),
            target_entity_name="code",
            target_member_names=("code",),
            turn_id="turn-1",
        )
        system_items = await bot._ingress_hook_runner.apply_system_enrichment(
            prepared.envelope,
            correlation_id=dispatch.correlation_id,
            target_entity_name="code",
            target_member_names=("code",),
            turn_id="turn-1",
        )

    assert "message enrichment" in (prepared.payload.model_prompt or "")
    assert [item.text for item in system_items] == ["system enrichment"]
    calls_by_label = {call.args[0]: call for call in mock_emit.call_args_list}
    assert calls_by_label["response_payload.apply_message_enrichment"].kwargs == {
        "room_id": "!room:localhost",
        "target_entity_name": "code",
        "hook_registered": True,
        "enrichment_item_count": 1,
    }
    assert calls_by_label["response_payload.apply_system_enrichment"].kwargs == {
        "room_id": "!room:localhost",
        "target_entity_name": "code",
        "hook_registered": True,
        "enrichment_item_count": 1,
    }
    assert isinstance(calls_by_label["response_payload.apply_message_enrichment"].args[1], float)
    assert isinstance(calls_by_label["response_payload.apply_system_enrichment"].args[1], float)


@pytest.mark.asyncio
async def test_user_message_cannot_spoof_hook_origin_to_bypass_message_received_hooks(tmp_path: Path) -> None:
    """User-authored events must not bypass message:received via hook metadata spoofing."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$spoofed-hook-origin",
            "sender": "@user:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "pretend automation",
                SOURCE_KIND_KEY: "hook",
                "com.mindroom.hook_source": "hook-plugin:message:received",
            },
        },
    )
    hook_calls: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def received(_ctx: MessageReceivedContext) -> None:
        hook_calls.append("called")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("hook-plugin", [received])])
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=_dispatch_context(bot),
    )
    bot._turn_policy.plan_turn = AsyncMock(return_value=DispatchPlan(kind="ignore"))

    await dispatch_test_turn(
        bot._turn_dispatcher,
        room,
        event,
        facts=bot._ingress_validator.classify(event, room_id=room.room_id),
    )

    assert hook_calls == ["called"]
    bot._turn_policy.plan_turn.assert_awaited_once()
    dispatch = bot._turn_policy.plan_turn.await_args.args[1]
    assert dispatch.envelope.source_kind == "message"


@pytest.mark.asyncio
async def test_dispatch_text_message_runs_message_received_before_command_parsing(tmp_path: Path) -> None:
    """Router command handling must still allow message:received hooks to suppress first."""
    bot = _agent_bot(tmp_path, agent_name="router")
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_router:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$hooked-command",
            "sender": "@user:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "!help",
            },
        },
    )
    hook_calls: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def received(ctx: MessageReceivedContext) -> None:
        hook_calls.append("called")
        ctx.suppress = True

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("hook-plugin", [received])])
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=_dispatch_context(bot),
    )
    bot._command_turn_executor.execute_if_owned = AsyncMock(return_value=True)
    turn_store = unwrap_extracted_collaborator(bot._turn_store)
    turn_store.record_turn = AsyncMock()

    await dispatch_test_turn(
        bot._turn_dispatcher,
        room,
        event,
        facts=bot._ingress_validator.classify(event, room_id=room.room_id),
    )

    assert hook_calls == ["called"]
    bot._command_turn_executor.execute_if_owned.assert_not_awaited()
    turn_store.record_turn.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_message_received_hook_waits_for_reload_and_rechecks_reply_authorization(tmp_path: Path) -> None:
    """An ingress hook must not run after a reply-policy reload revokes its sender."""
    sender_id = "@user:localhost"
    bot = _agent_bot(tmp_path)
    bot.config.agents[bot.agent_name].access = ResponderAccessConfig(users=[sender_id])
    denied_config = bot.config.model_copy(deep=True)
    denied_config.agents[bot.agent_name].access = ResponderAccessConfig(users=[])
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id=bot.matrix_id.full_id)
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$hook-during-reload",
            "sender": sender_id,
            "origin_server_ts": 1234567890,
            "content": {"msgtype": "m.text", "body": "hello"},
        },
    )
    hook_calls: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def received(_ctx: MessageReceivedContext) -> None:
        hook_calls.append("called")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("hook-plugin", [received])])
    lookup_started = asyncio.Event()
    release_lookup = asyncio.Event()

    async def delayed_context(*_args: object, **_kwargs: object) -> object:
        lookup_started.set()
        await release_lookup.wait()
        return _dispatch_context(bot)

    bot._conversation_resolver.extract_dispatch_context = AsyncMock(side_effect=delayed_context)
    gate = bot._runtime_view.response_admission_gate
    prepare_task = asyncio.create_task(
        bot._turn_dispatcher._prepare_dispatch(
            make_test_turn(
                room,
                event,
                facts=bot._ingress_validator.classify(event, room_id=room.room_id),
                handled_turn=TurnRecord.create([event.event_id]),
            ),
        ),
    )
    await asyncio.wait_for(lookup_started.wait(), timeout=1)
    assert gate.close_if_idle()
    bot.orchestrator.config = denied_config
    release_lookup.set()
    await asyncio.sleep(0)
    try:
        assert not prepare_task.done()
        assert hook_calls == []
    finally:
        gate.reopen()
        prepared = await prepare_task

    assert prepared is None
    assert hook_calls == []


@pytest.mark.asyncio
async def test_prepare_dispatch_compacts_all_source_events_when_hooks_suppress_batch(tmp_path: Path) -> None:
    """Hook suppression should compact every source event in a coalesced batch."""
    bot = _agent_bot(tmp_path, agent_name="router")
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_router:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$m2",
            "sender": "@user:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "hello",
            },
        },
    )

    @hook(EVENT_MESSAGE_RECEIVED)
    async def received(ctx: MessageReceivedContext) -> None:
        ctx.suppress = True

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("hook-plugin", [received])])
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=_dispatch_context(bot),
    )
    turn_store = unwrap_extracted_collaborator(bot._turn_store)
    turn_store.record_turn = AsyncMock()
    settle_ignored = AsyncMock()
    replace_turn_deps(bot, settle_ignored_sources=settle_ignored)

    dispatch = await bot._turn_dispatcher._prepare_dispatch(
        make_test_turn(
            room,
            event,
            facts=bot._ingress_validator.classify(event, room_id=room.room_id),
            handled_turn=TurnRecord.create(["$m1", "$m2"]),
        ),
    )

    assert dispatch is None
    turn_store.record_turn.assert_not_called()
    settle_ignored.assert_awaited_once_with(("$m1", "$m2"))


@pytest.mark.asyncio
async def test_dispatch_text_message_hydrates_sidecar_body_for_hooks_and_prompt(tmp_path: Path) -> None:
    """Inbound dispatch should use the canonical sidecar body everywhere downstream."""
    bot = _agent_bot(tmp_path)
    bot.client = AsyncMock(spec=nio.AsyncClient)
    serve_media_from_download(bot.client)
    bot.client.rooms = {}
    bot.client.user_id = bot.matrix_id.full_id
    bot.client.download = AsyncMock(
        return_value=MagicMock(
            spec=nio.DownloadResponse,
            body=json.dumps(
                {
                    "msgtype": "m.text",
                    "body": "@mindroom_code:localhost what is 99+1?",
                    "m.mentions": {"user_ids": ["@mindroom_code:localhost"]},
                },
            ).encode("utf-8"),
        ),
    )
    turn_store = unwrap_extracted_collaborator(bot._turn_store)
    turn_store.is_handled = AsyncMock(return_value=False)
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=_dispatch_context(bot),
    )
    bot._turn_policy.plan_turn = AsyncMock(
        return_value=DispatchPlan(
            kind="respond",
            response_action=ResponseAction(kind="individual"),
        ),
    )
    bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments = AsyncMock(
        return_value=DispatchPayload(prompt="unused"),
    )
    bot._turn_dispatcher._execute_response_action = AsyncMock()
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.Event.parse_event(
        {
            "event_id": "$sidecar-message",
            "sender": "@user:localhost",
            "origin_server_ts": 1234567890,
            "type": "m.room.message",
            "content": {
                "msgtype": "m.file",
                "body": "@mindroom_code:localhost [Message continues in attached file]",
                "info": {"mimetype": "application/json"},
                "io.mindroom.long_text": {
                    "version": 2,
                    "encoding": "matrix_event_content_json",
                },
                "url": "mxc://server/inbound-sidecar",
            },
        },
    )
    captured_bodies: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def received(ctx: MessageReceivedContext) -> None:
        captured_bodies.append(ctx.envelope.body)

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("hook-plugin", [received])])

    assert isinstance(event, nio.RoomMessageFile)
    await bot._on_media_message(room, event)
    await bot._coalescing_gate.drain_all()

    assert captured_bodies == ["@mindroom_code:localhost what is 99+1?"]
    execute_args = bot._turn_dispatcher._execute_response_action.await_args.args
    assert execute_args[1].body == "@mindroom_code:localhost what is 99+1?"
    assert isinstance(execute_args[4], DispatchPayloadInputs)
    await prepare_payload_via_seam(bot, execute_args)
    payload_request = bot._inbound_turn_normalizer.build_dispatch_payload_with_attachments.await_args.args[0]
    assert payload_request.prompt == "@mindroom_code:localhost what is 99+1?"


@pytest.mark.asyncio
async def test_agent_lifecycle_hooks_can_send_without_global_registration(tmp_path: Path) -> None:
    """Agent lifecycle hooks should receive a bound sender directly on the context."""
    bot = _hook_bot(tmp_path)
    bot.client = AsyncMock()

    captured_content: dict[str, object] = {}

    async def mock_send(
        _client: object,
        _room_id: str,
        content: dict[str, object],
        **_kwargs: object,
    ) -> object:
        captured_content.update(content)
        return delivered_matrix_event("$hook-event", content)

    @hook(EVENT_AGENT_STARTED)
    async def started(ctx: AgentLifecycleContext) -> None:
        await ctx.send_message("!room:localhost", "router started")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("hook-plugin", [started])])

    with patch("mindroom.hooks.sender.send_matrix_message", side_effect=mock_send):
        await bot._emit_agent_lifecycle_event(EVENT_AGENT_STARTED)

    assert captured_content[SOURCE_KIND_KEY] == "hook"
    assert captured_content["com.mindroom.hook_source"] == "hook-plugin:agent:started"


@pytest.mark.asyncio
async def test_trigger_dispatch_sets_hook_dispatch_source_kind(tmp_path: Path) -> None:
    """trigger_dispatch=True should set source_kind to hook_dispatch instead of hook."""
    bot = _hook_bot(tmp_path)
    bot.client = AsyncMock()

    captured_content: dict[str, object] = {}

    async def mock_send(
        _client: object,
        _room_id: str,
        content: dict[str, object],
        **_kwargs: object,
    ) -> object:
        captured_content.update(content)
        return delivered_matrix_event("$hook-event", content)

    @hook(EVENT_AGENT_STARTED)
    async def started(ctx: AgentLifecycleContext) -> None:
        await ctx.send_message("!room:localhost", "dispatch me", trigger_dispatch=True)

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("hook-plugin", [started])])

    with patch("mindroom.hooks.sender.send_matrix_message", side_effect=mock_send):
        await bot._emit_agent_lifecycle_event(EVENT_AGENT_STARTED)

    assert captured_content[SOURCE_KIND_KEY] == "hook_dispatch"
    expected_requester = mindroom_user_id(bot.config, bot.runtime_paths)
    if expected_requester is None:
        assert ORIGINAL_SENDER_KEY not in captured_content
    else:
        assert captured_content[ORIGINAL_SENDER_KEY] == expected_requester


@pytest.mark.asyncio
async def test_prepare_dispatch_allows_hook_dispatch_without_mention(tmp_path: Path) -> None:
    """hook_dispatch messages from agents should bypass the agent-not-mentioned filter."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$hook-dispatch-msg",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "restart notification",
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "restart-notify:bot:ready",
            },
        },
    )

    # No mentions — am_i_mentioned is False
    no_mention_context = MessageContext(
        am_i_mentioned=False,
        is_thread=False,
        thread_id=None,
        thread_history=[],
        mentioned_agents=[],
        has_non_agent_mentions=False,
    )
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=no_mention_context,
    )

    dispatch = await bot._turn_dispatcher._prepare_dispatch(
        make_test_turn(
            room,
            event,
            facts=bot._ingress_validator.classify(event, room_id=room.room_id),
            handled_turn=TurnRecord.create([event.event_id]),
        ),
    )

    # Should NOT be filtered despite sender being an agent and no mention
    assert dispatch is not None
    assert dispatch.envelope.source_kind == "hook_dispatch"


@pytest.mark.asyncio
async def test_prepare_dispatch_reruns_message_received_for_hook_dispatch_from_non_message_hooks(
    tmp_path: Path,
) -> None:
    """hook_dispatch from non-message hooks should still run message:received hooks."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$hook-dispatch-msg",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "restart notification",
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "restart-notify:bot:ready",
            },
        },
    )
    hook_calls: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def received(_ctx: MessageReceivedContext) -> None:
        hook_calls.append("called")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("hook-plugin", [received])])
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=MessageContext(
            am_i_mentioned=False,
            is_thread=False,
            thread_id=None,
            thread_history=[],
            mentioned_agents=[],
            has_non_agent_mentions=False,
        ),
    )

    dispatch = await bot._turn_dispatcher._prepare_dispatch(
        make_test_turn(
            room,
            event,
            facts=bot._ingress_validator.classify(event, room_id=room.room_id),
            handled_turn=TurnRecord.create([event.event_id]),
        ),
    )

    assert dispatch is not None
    assert hook_calls == ["called"]
    assert dispatch.envelope.source_kind == "hook_dispatch"


@pytest.mark.asyncio
async def test_hook_dispatch_from_message_received_reenters_once_and_skips_origin_plugin(
    tmp_path: Path,
) -> None:
    """First-hop hook_dispatch should re-enter message:received once and skip only the origin plugin."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$hook-dispatch-msg",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "restart notification",
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "origin-plugin:message:received",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
        },
    )
    hook_calls: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def origin(_ctx: MessageReceivedContext) -> None:
        hook_calls.append("origin")

    @hook(EVENT_MESSAGE_RECEIVED)
    async def other(_ctx: MessageReceivedContext) -> None:
        hook_calls.append("other")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
        [_plugin("origin-plugin", [origin]), _plugin("other-plugin", [other])],
    )
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=MessageContext(
            am_i_mentioned=False,
            is_thread=False,
            thread_id=None,
            thread_history=[],
            mentioned_agents=[],
            has_non_agent_mentions=False,
        ),
    )

    dispatch = await bot._turn_dispatcher._prepare_dispatch(
        make_test_turn(
            room,
            event,
            facts=bot._ingress_validator.classify(event, room_id=room.room_id),
            handled_turn=TurnRecord.create([event.event_id]),
        ),
    )

    assert dispatch is not None
    assert hook_calls == ["other"]
    assert dispatch.envelope.source_kind == "hook_dispatch"
    assert dispatch.envelope.hook_source == "origin-plugin:message:received"
    assert dispatch.envelope.message_received_depth == 1


@pytest.mark.asyncio
async def test_hook_dispatch_from_message_received_stops_reentry_after_first_synthetic_hop(
    tmp_path: Path,
) -> None:
    """Deeper synthetic hops should not keep re-entering message:received across plugins."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$hook-dispatch-msg",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "restart notification",
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "other-plugin:message:received",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 2,
            },
        },
    )
    hook_calls: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def origin(_ctx: MessageReceivedContext) -> None:
        hook_calls.append("origin")

    @hook(EVENT_MESSAGE_RECEIVED)
    async def other(_ctx: MessageReceivedContext) -> None:
        hook_calls.append("other")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
        [_plugin("origin-plugin", [origin]), _plugin("other-plugin", [other])],
    )
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=MessageContext(
            am_i_mentioned=False,
            is_thread=False,
            thread_id=None,
            thread_history=[],
            mentioned_agents=[],
            has_non_agent_mentions=False,
        ),
    )

    dispatch = await bot._turn_dispatcher._prepare_dispatch(
        make_test_turn(
            room,
            event,
            facts=bot._ingress_validator.classify(event, room_id=room.room_id),
            handled_turn=TurnRecord.create([event.event_id]),
        ),
    )

    assert dispatch is not None
    assert hook_calls == []
    assert dispatch.envelope.source_kind == "hook_dispatch"
    assert dispatch.envelope.message_received_depth == 2


@pytest.mark.asyncio
async def test_deep_hook_dispatch_stops_before_command_or_response_dispatch(tmp_path: Path) -> None:
    """A deeper synthetic hook relay stops at ingress, before it can run as a command or reach the queue."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$deep-hook-dispatch",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "follow-up automation",
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "origin-plugin:message:before_response",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 2,
            },
        },
    )
    bot._inbound_turn_normalizer.resolve_text_event = AsyncMock(return_value=_prepared_text_event(event))
    replace_turn_deps(bot, normalizer=bot._inbound_turn_normalizer)
    with patch.object(TurnDispatcher, "dispatch_turn", new_callable=AsyncMock) as mock_dispatch:
        outcome = await bot._turn_ingress.handle_text_event(room, event)
        await bot._coalescing_gate.drain_all()

    assert outcome is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    bot._inbound_turn_normalizer.resolve_text_event.assert_awaited_once()
    mock_dispatch.assert_not_awaited()


@pytest.mark.asyncio
async def test_deep_hook_dispatch_does_not_consume_interactive_answer_on_message_path(tmp_path: Path) -> None:
    """Deep synthetic relays should stop before interactive answers are consumed."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$deep-hook-interactive",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "1",
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "origin-plugin:message:before_response",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 2,
            },
        },
    )
    interactive_questions = MagicMock()
    interactive_questions.claim_interactive_text = AsyncMock()
    replace_turn_deps(bot, interactive_questions=interactive_questions)
    bot._turn_ingress._precheck_dispatch_event = AsyncMock(return_value=True)
    bot._inbound_turn_normalizer.resolve_text_event = AsyncMock(return_value=_prepared_text_event(event))
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=_dispatch_context(bot),
    )
    with patch.object(TurnDispatcher, "dispatch_turn", new_callable=AsyncMock) as mock_dispatch:
        await bot._on_message(room, event)

    interactive_questions.claim_interactive_text.assert_not_awaited()
    mock_dispatch.assert_not_awaited()


@pytest.mark.asyncio
async def test_first_hop_hook_dispatch_does_not_consume_interactive_answer_on_message_path(tmp_path: Path) -> None:
    """First-hop synthetic hook traffic should not answer interactive prompts."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$first-hop-hook-interactive",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "1",
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "origin-plugin:bot:ready",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
        },
    )
    interactive_questions = MagicMock()
    interactive_questions.claim_interactive_text = AsyncMock()
    replace_turn_deps(bot, interactive_questions=interactive_questions)
    bot._turn_ingress._precheck_dispatch_event = AsyncMock(return_value=True)
    bot._inbound_turn_normalizer.resolve_text_event = AsyncMock(return_value=_prepared_text_event(event))
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=_dispatch_context(bot),
    )
    with patch.object(TurnDispatcher, "dispatch_turn", new_callable=AsyncMock) as mock_dispatch:
        await bot._on_message(room, event)
        await bot._coalescing_gate.drain_all()

    interactive_questions.claim_interactive_text.assert_not_awaited()
    mock_dispatch.assert_awaited_once()


@pytest.mark.asyncio
async def test_first_hop_plain_hook_from_non_message_hook_still_dispatches(tmp_path: Path) -> None:
    """First-hop plain hook messages from non-message hooks should still reach normal dispatch."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$plain-hook-first-hop",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "@mindroom_code:localhost restart notification",
                SOURCE_KIND_KEY: "hook",
                "com.mindroom.hook_source": "restart-notify:bot:ready",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
        },
    )
    hook_calls: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def received(_ctx: MessageReceivedContext) -> None:
        hook_calls.append("called")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_plugin("hook-plugin", [received])])
    bot._inbound_turn_normalizer.resolve_text_event = AsyncMock(return_value=_prepared_text_event(event))
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=_dispatch_context(bot),
    )
    bot._turn_policy.plan_turn = AsyncMock(return_value=DispatchPlan(kind="ignore"))

    await dispatch_test_turn(
        bot._turn_dispatcher,
        room,
        event,
        facts=bot._ingress_validator.classify(event, room_id=room.room_id),
    )

    bot._turn_policy.plan_turn.assert_awaited_once()
    assert hook_calls == ["called"]


@pytest.mark.asyncio
async def test_first_hop_hook_dispatch_sidecar_preview_skips_interactive_answer_but_dispatches(
    tmp_path: Path,
) -> None:
    """First-hop sidecar previews should skip interactive consumption and still dispatch."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    sidecar_event = nio.Event.parse_event(
        {
            "event_id": "$sidecar-hook-dispatch",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "type": "m.room.message",
            "content": {
                "msgtype": "m.file",
                "body": "1 [Message continues in attached file]",
                "info": {"mimetype": "application/json"},
                "io.mindroom.long_text": {
                    "version": 2,
                    "encoding": "matrix_event_content_json",
                },
                "url": "mxc://server/inbound-sidecar",
                # A long text's preview carries its classification keys; the sidecar holds the full text.
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "origin-plugin:bot:ready",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
        },
    )
    prepared_text_event = PreparedIngress(
        sender="@mindroom_router:localhost",
        event_id="$sidecar-hook-dispatch",
        body="1",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "1",
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "origin-plugin:bot:ready",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
        },
    )
    bot._inbound_turn_normalizer.resolve_text_event = AsyncMock(return_value=prepared_text_event)
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=_dispatch_context(bot),
    )
    interactive_questions = MagicMock()
    interactive_questions.claim_interactive_text = AsyncMock()
    replace_turn_deps(bot, interactive_questions=interactive_questions)
    with patch.object(TurnDispatcher, "dispatch_turn", new_callable=AsyncMock) as mock_dispatch:
        assert isinstance(sidecar_event, nio.RoomMessageFile)
        ticket = bot._turn_ingress.reserve_prompt_ingress_order(
            room,
            "@mindroom_router:localhost",
        )
        handled = await bot._turn_ingress._normalize_and_dispatch_text(
            room,
            sidecar_event,
            bot._ingress_validator.classify(sidecar_event, room_id=room.room_id),
            ticket=ticket,
            coalescing_thread_id=None,
        )
        ticket.close()
        await bot._coalescing_gate.drain_all()

    assert handled is TurnDispatchOutcome.DEFERRED
    interactive_questions.claim_interactive_text.assert_not_awaited()
    mock_dispatch.assert_awaited_once()


@pytest.mark.asyncio
async def test_deep_hook_dispatch_sidecar_preview_stops_before_interactive_or_dispatch(tmp_path: Path) -> None:
    """Deep sidecar previews should stop before interactive handling or text dispatch."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    sidecar_event = nio.Event.parse_event(
        {
            "event_id": "$sidecar-deep-hook-dispatch",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "type": "m.room.message",
            "content": {
                "msgtype": "m.file",
                "body": "follow-up [Message continues in attached file]",
                "info": {"mimetype": "application/json"},
                "io.mindroom.long_text": {
                    "version": 2,
                    "encoding": "matrix_event_content_json",
                },
                "url": "mxc://server/inbound-sidecar",
                # A long text's preview carries its classification keys; the sidecar holds the full text.
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "origin-plugin:message:before_response",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 2,
            },
        },
    )
    prepared_text_event = PreparedIngress(
        sender="@mindroom_router:localhost",
        event_id="$sidecar-deep-hook-dispatch",
        body="follow-up",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "follow-up",
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "origin-plugin:message:before_response",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 2,
            },
        },
    )
    bot._inbound_turn_normalizer.resolve_text_event = AsyncMock(return_value=prepared_text_event)
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=_dispatch_context(bot),
    )
    interactive_questions = MagicMock()
    interactive_questions.claim_interactive_text = AsyncMock()
    replace_turn_deps(bot, interactive_questions=interactive_questions)
    with patch.object(TurnDispatcher, "dispatch_turn", new_callable=AsyncMock) as mock_dispatch:
        assert isinstance(sidecar_event, nio.RoomMessageFile)
        ticket = bot._turn_ingress.reserve_prompt_ingress_order(
            room,
            "@mindroom_router:localhost",
        )
        handled = await bot._turn_ingress._normalize_and_dispatch_text(
            room,
            sidecar_event,
            bot._ingress_validator.classify(sidecar_event, room_id=room.room_id),
            ticket=ticket,
            coalescing_thread_id=None,
        )
        ticket.close()

    assert handled is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    interactive_questions.claim_interactive_text.assert_not_awaited()
    mock_dispatch.assert_not_awaited()


@pytest.mark.asyncio
async def test_first_hop_prepared_text_hook_dispatch_still_reaches_dispatch(tmp_path: Path) -> None:
    """Prepared synthetic text should keep first-hop hook dispatch behavior."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = PreparedIngress(
        sender="@mindroom_router:localhost",
        event_id="$prepared-hook-dispatch",
        body="@mindroom_code:localhost follow up",
        source={
            "content": {
                "msgtype": "m.text",
                "body": "@mindroom_code:localhost follow up",
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "origin-plugin:bot:ready",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
        },
    )
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=_dispatch_context(bot),
    )
    bot._turn_policy.plan_turn = AsyncMock(return_value=DispatchPlan(kind="ignore"))

    await dispatch_test_turn(
        bot._turn_dispatcher,
        room,
        event,
        facts=bot._ingress_validator.classify(event, room_id=room.room_id),
    )

    bot._turn_policy.plan_turn.assert_awaited_once()
    dispatch = bot._turn_policy.plan_turn.await_args.args[1]
    assert dispatch.envelope.source_kind == "hook_dispatch"
    assert dispatch.envelope.message_received_depth == 1


@pytest.mark.asyncio
async def test_prepare_dispatch_still_filters_plain_hook_without_mention(tmp_path: Path) -> None:
    """Plain hook messages from agents without mentions should still be filtered."""
    bot = _agent_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$plain-hook-msg",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "plain hook message",
                SOURCE_KIND_KEY: "hook",
                "com.mindroom.hook_source": "some-plugin:message:received",
            },
        },
    )

    no_mention_context = MessageContext(
        am_i_mentioned=False,
        is_thread=False,
        thread_id=None,
        thread_history=[],
        mentioned_agents=[],
        has_non_agent_mentions=False,
    )
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=no_mention_context,
    )

    dispatch = await bot._turn_dispatcher._prepare_dispatch(
        make_test_turn(
            room,
            event,
            facts=bot._ingress_validator.classify(event, room_id=room.room_id),
            handled_turn=TurnRecord.create(
                [event.event_id],
                requester_id="@mindroom_router:localhost",
            ),
        ),
    )

    # Plain hook messages without mention should still be filtered
    assert dispatch is None


@pytest.mark.asyncio
async def test_router_precheck_allows_self_authored_hook_dispatch_without_requester(tmp_path: Path) -> None:
    """Router-authored hook_dispatch without preserved requester should survive ingress precheck."""
    bot = _hook_bot(tmp_path)
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_router:localhost")
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$router-hook-dispatch",
            "sender": "@mindroom_router:localhost",
            "origin_server_ts": 1234567890,
            "content": {
                "msgtype": "m.text",
                "body": "restart notification",
                SOURCE_KIND_KEY: "hook_dispatch",
                "com.mindroom.hook_source": "hook-plugin:agent:started",
            },
        },
    )
    bot.orchestrator.hook_registry_state.registry = HookRegistry.empty()
    bot._conversation_resolver.extract_dispatch_context = AsyncMock(
        return_value=MessageContext(
            am_i_mentioned=False,
            is_thread=False,
            thread_id=None,
            thread_history=[],
            mentioned_agents=[],
            has_non_agent_mentions=False,
        ),
    )

    facts = bot._ingress_validator.classify(event, room_id=room.room_id)

    assert await bot._turn_ingress._precheck_dispatch_event(room, event, facts) is True
    assert facts.lane_requester_id == "@mindroom_router:localhost"

    dispatch = await bot._turn_dispatcher._prepare_dispatch(
        make_test_turn(
            room,
            event,
            facts=facts,
            handled_turn=TurnRecord.create([event.event_id]),
        ),
    )

    assert dispatch is not None
    assert dispatch.requester_user_id == "@mindroom_router:localhost"
    assert dispatch.envelope.source_kind == "hook_dispatch"


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_precheck_authorizes_hook_dispatch_against_explicit_requester(tmp_path: Path) -> None:
    """A real hook send reaches a restricted responder only when its explicit requester has access."""
    allowed, denied = "@allowed:localhost", "@denied:localhost"
    bot = _wired_bot(with_responder_access(_config(tmp_path), "code", users=[allowed]), "code")
    turn_store = unwrap_extracted_collaborator(bot._turn_store)
    turn_store.is_handled = AsyncMock(return_value=False)
    turn_store.record_turn = AsyncMock()
    room = nio.MatrixRoom(room_id="!room:localhost", own_user_id="@mindroom_code:localhost")
    room.canonical_alias = None
    bot.client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room.room_id])
    bot.client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember("@mindroom_code:localhost", None, None)],
        room_id=room.room_id,
    )
    await refresh_memberships(bot._runtime_view.agent_reply_memberships, bot.config, bot.runtime_paths, bot.client)

    ctx = AgentLifecycleContext(
        EVENT_AGENT_STARTED,
        bot.config,
        bot.runtime_paths,
        "restart",
        entity_name="router",
        entity_type="router",
        rooms=(room.room_id,),
        matrix_user_id="@mindroom_router:localhost",
        plugin_name="resume-plugin",
        message_sender=build_hook_message_sender(
            bot.client,
            bot.config,
            bot.runtime_paths,
            conversation_reader=make_conversation_reader_mock(),
        ),
    )
    validator = bot._ingress_validator
    send = AsyncMock(side_effect=[delivered_matrix_event("$allowed"), delivered_matrix_event("$denied")])
    with patch("mindroom.hooks.sender.send_matrix_message", send):
        for requester in (allowed, denied):
            event_id = await ctx.send_message(
                room.room_id,
                "restart notification",
                trigger_dispatch=True,
                requester_id=requester,
                extra_content={ORIGINAL_SENDER_KEY: allowed},
            )
            event = nio.RoomMessageText.from_dict(
                {
                    "event_id": event_id,
                    "sender": ctx.matrix_user_id,
                    "origin_server_ts": 1234567890,
                    "content": stamped(send.await_args.args[2], send.await_args.kwargs["provenance"]),
                },
            )
            facts = validator.classify(event, room_id=room.room_id)
            assert facts.run_requester_id == requester
            assert await validator.precheck_event(room, event, facts) is (requester == allowed)

    turn_store.record_turn.assert_awaited_once_with(TurnRecord.create(["$denied"]), room_id=room.room_id)
