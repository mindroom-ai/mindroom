"""Test that the 🛑 emoji can be reused for other purposes when not stopping generation."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path  # noqa: TC003
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest

from mindroom.config.main import Config
from mindroom.constants import ORIGINAL_SENDER_KEY, SOURCE_KIND_KEY
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.matrix.message_builder import build_reaction_content
from mindroom.matrix.users import AgentMatrixUser
from mindroom.message_target import MessageTarget
from mindroom.turn_record import TurnRecord
from tests.access_schema_support import with_current_room_member_access
from tests.bot_helpers import dispatch_reaction_durably, make_test_agent_bot
from tests.identity_helpers import entity_ids
from tests.reply_span_helpers import reply_span
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.support.config_reload import orchestrator_runtime_paths
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_mocks import install_send_response_mock

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.bot import AgentBot


def _stop_test_config(tmp_path: Path, *, include_helper: bool = False) -> Config:
    agents: dict[str, dict[str, object]] = {
        "test_agent": {"display_name": "Test Agent", "rooms": ["!test:example.com"]},
    }
    if include_helper:
        agents["helper"] = {"display_name": "Helper Agent", "rooms": ["!test:example.com"]}
    return bind_runtime_paths(
        with_current_room_member_access(Config(agents=agents, authorization={})),
        test_runtime_paths(tmp_path),
    )


def _stop_test_agent_user(config: Config) -> AgentMatrixUser:
    matrix_id = entity_ids(config, runtime_paths_for(config))["test_agent"]
    return AgentMatrixUser(
        agent_name="test_agent",
        user_id=matrix_id.full_id,
        display_name="Test Agent",
        password="test_password",  # noqa: S106
    )


async def _record_pending_turn(bot: AgentBot, message_id: str, target: MessageTarget) -> None:
    """Record the turn whose response is still being generated in ``message_id``."""
    await bot._turn_store.record_pending_turn(
        TurnRecord.create(
            [f"{message_id}-source"],
            response_event_id=message_id,
            completed=False,
            response_owner=bot.agent_name,
            requester_id="@user:example.com",
            conversation_target=target,
        ),
    )


@asynccontextmanager
async def _generating(bot: AgentBot, message_id: str, target: MessageTarget) -> AsyncIterator[None]:
    """Run the block while ``message_id`` shows a reply still being generated."""
    await _record_pending_turn(bot, message_id, target)
    async with reply_span(
        bot.journal_principal(),
        source_event_id=f"{message_id}-source",
        room_id=target.room_id,
        thread_id=target.resolved_thread_id,
        entity_name=bot.agent_name,
        placeholder_event_id=message_id,
    ):
        # A Stop by a permitted sender would reach this reply.
        assert await bot._user_stop_reconciler.accepts_reply_stop(message_id, target.room_id)
        yield


async def _assert_not_stopped(bot: AgentBot, message_id: str) -> None:
    """Neither the turn nor the reply showing ``message_id`` recorded a Stop."""
    pending = await bot._turn_store.get_turn_record(f"{message_id}-source")
    assert pending is not None
    assert not pending.completed
    reply = await bot.journal_principal().replies.for_event(message_id)
    assert reply is not None
    assert not reply.unapplied_stop


@pytest.mark.asyncio
async def test_stop_emoji_without_a_running_reply_is_an_interactive_reaction(tmp_path: Path) -> None:
    """A 🛑 reaction stops only a running reply; on any other message it is an ordinary reaction."""
    config = _stop_test_config(tmp_path)
    agent_user = _stop_test_agent_user(config)

    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!test:example.com"],
    )

    # Set up the bot with necessary mocks
    bot.client = AsyncMock(spec=nio.AsyncClient)
    bot.client.user_id = agent_user.user_id
    # A bot handles a room's events as one in the room, which its client lists.
    bot.client.rooms = {"!test:example.com": None}
    bot.logger = MagicMock()

    # Create a room and reaction event
    room = nio.MatrixRoom(room_id="!test:example.com", own_user_id=agent_user.user_id)

    # Create a 🛑 reaction event
    reaction_event = nio.ReactionEvent.from_dict(
        {
            "content": {
                "m.relates_to": {
                    "rel_type": "m.annotation",
                    "event_id": "$message:example.com",
                    "key": "🛑",
                },
            },
            "event_id": "$reaction:example.com",
            "sender": "@user:example.com",
            "origin_server_ts": 1000000,
            "type": "m.reaction",
            "room_id": "!test:example.com",
        },
    )

    claim_interactive = AsyncMock(return_value=None)
    with patch.object(
        unwrap_extracted_collaborator(bot._journal_dispatcher),
        "claim_interactive_reaction",
        new=claim_interactive,
    ):
        await dispatch_reaction_durably(bot, room, reaction_event)

        claim_interactive.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("sender_entity", ["helper", "test_agent"])
async def test_stop_emoji_from_agent_falls_through(tmp_path: Path, sender_entity: str) -> None:
    """Test that 🛑 reactions from agents, the bot's own Stop button included, fall through to other handlers."""
    config = bind_runtime_paths(
        with_current_room_member_access(
            Config(
                agents={
                    "test_agent": {"display_name": "Test Agent", "rooms": ["!test:localhost"]},
                    "helper": {"display_name": "Helper Agent", "rooms": ["!test:localhost"]},
                },
                authorization={},
            ),
        ),
        test_runtime_paths(tmp_path),
    )
    ids = entity_ids(config, runtime_paths_for(config))

    agent_user = AgentMatrixUser(
        agent_name="test_agent",
        user_id=ids["test_agent"].full_id,
        display_name="Test Agent",
        password="test_password",  # noqa: S106
    )

    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!test:localhost"],
    )

    # Set up the bot
    bot.client = AsyncMock(spec=nio.AsyncClient)
    bot.client.user_id = agent_user.user_id
    # A bot handles a room's events as one in the room, which its client lists.
    bot.client.rooms = {"!test:example.com": None}
    bot.logger = MagicMock()

    room = nio.MatrixRoom(room_id="!test:localhost", own_user_id=agent_user.user_id)

    # Create a plain 🛑 reaction from an agent: another one, or this bot's own Stop button
    reaction_event = nio.ReactionEvent.from_dict(
        {
            "content": {
                "m.relates_to": {
                    "rel_type": "m.annotation",
                    "event_id": "$message:example.com",
                    "key": "🛑",
                },
            },
            "event_id": "$reaction:example.com",
            "sender": ids[sender_entity].full_id,
            "origin_server_ts": 1000000,
            "type": "m.reaction",
            "room_id": "!test:localhost",
        },
    )

    claim_interactive = AsyncMock(return_value=None)
    with patch.object(
        unwrap_extracted_collaborator(bot._journal_dispatcher),
        "claim_interactive_reaction",
        new=claim_interactive,
    ):
        async with _generating(
            bot,
            "$message:example.com",
            MessageTarget.resolve("!test:localhost", None, "$message:example.com"),
        ):
            await dispatch_reaction_durably(bot, room, reaction_event)

            # Managed-agent reactions cannot answer this agent's interactive prompt.
            claim_interactive.assert_not_awaited()
            # Agents can't stop generation.
            await _assert_not_stopped(bot, "$message:example.com")


def _relayed_stop_reaction(config: Config, requester_id: str) -> nio.ReactionEvent:
    """Return the 🛑 the helper agent's stop_agent_reply call sends for ``requester_id``."""
    return nio.ReactionEvent.from_dict(
        {
            "content": {
                **build_reaction_content("$message:example.com", "🛑"),
                ORIGINAL_SENDER_KEY: requester_id,
                SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            },
            "event_id": "$reaction:example.com",
            "sender": entity_ids(config, runtime_paths_for(config))["helper"].full_id,
            "origin_server_ts": 1000000,
            "type": "m.reaction",
            "room_id": "!test:example.com",
        },
    )


@pytest.mark.asyncio
async def test_stop_emoji_from_agent_relaying_its_requester_stops_the_reply(tmp_path: Path) -> None:
    """An agent's 🛑 that relays the user it acts for stops the reply, as that user's own 🛑 would."""
    config = _stop_test_config(tmp_path, include_helper=True)
    agent_user = _stop_test_agent_user(config)
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!test:example.com"],
    )
    bot.client = AsyncMock(spec=nio.AsyncClient)
    bot.client.user_id = agent_user.user_id
    # A bot handles a room's events as one in the room, which its client lists.
    bot.client.rooms = {"!test:example.com": None}
    bot.logger = MagicMock()
    room = nio.MatrixRoom(room_id="!test:example.com", own_user_id=agent_user.user_id)

    async with _generating(
        bot,
        "$message:example.com",
        MessageTarget.resolve("!test:example.com", None, "$message:example.com"),
    ):
        await dispatch_reaction_durably(bot, room, _relayed_stop_reaction(config, "@user:example.com"))

        reply = await bot.journal_principal().replies.for_event("$message:example.com")
        assert reply is not None
        assert reply.stop_receipt_order is not None


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_stop_emoji_from_agent_relaying_a_requester_without_access_is_ignored(tmp_path: Path) -> None:
    """A relayed Stop applies the relayed user's access to the reply's agent, not the relaying agent's."""
    config = bind_runtime_paths(
        Config(
            agents={
                "test_agent": {
                    "display_name": "Test Agent",
                    "rooms": ["!test:example.com"],
                    "access": {"users": ["@alice:example.com"]},
                },
                "helper": {"display_name": "Helper Agent", "rooms": ["!test:example.com"]},
            },
        ),
        orchestrator_runtime_paths(tmp_path, config_path=tmp_path / "config.yaml"),
    )
    agent_user = _stop_test_agent_user(config)
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!test:example.com"],
    )
    bot.client = AsyncMock(spec=nio.AsyncClient)
    bot.client.user_id = agent_user.user_id
    # A bot handles a room's events as one in the room, which its client lists.
    bot.client.rooms = {"!test:example.com": None}
    bot.logger = MagicMock()
    room = nio.MatrixRoom(room_id="!test:example.com", own_user_id=agent_user.user_id)

    async with _generating(
        bot,
        "$message:example.com",
        MessageTarget.resolve("!test:example.com", None, "$message:example.com"),
    ):
        await dispatch_reaction_durably(bot, room, _relayed_stop_reaction(config, "@bob:example.com"))

        await _assert_not_stopped(bot, "$message:example.com")


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_stop_reaction_blocked_by_reply_permissions(tmp_path: Path) -> None:
    """Disallowed senders must not trigger stop or send confirmation via 🛑 reaction."""
    config = bind_runtime_paths(
        Config(
            agents={
                "test_agent": {
                    "display_name": "Test Agent",
                    "rooms": ["!test:example.com"],
                    "access": {"users": ["@alice:example.com"]},
                },
            },
        ),
        orchestrator_runtime_paths(tmp_path, config_path=tmp_path / "config.yaml"),
    )
    agent_user = _stop_test_agent_user(config)

    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!test:example.com"],
    )
    bot.client = AsyncMock(spec=nio.AsyncClient)
    bot.client.user_id = agent_user.user_id
    # A bot handles a room's events as one in the room, which its client lists.
    bot.client.rooms = {"!test:example.com": None}
    bot.logger = MagicMock()

    room = nio.MatrixRoom(room_id="!test:example.com", own_user_id=agent_user.user_id)

    # Disallowed sender reacts with stop emoji
    reaction_event = nio.ReactionEvent.from_dict(
        {
            "content": {
                "m.relates_to": {
                    "rel_type": "m.annotation",
                    "event_id": "$message:example.com",
                    "key": "🛑",
                },
            },
            "event_id": "$reaction_bob:example.com",
            "sender": "@bob:example.com",
            "origin_server_ts": 1000000,
            "type": "m.reaction",
            "room_id": "!test:example.com",
        },
    )

    send_response = AsyncMock()
    install_send_response_mock(bot, send_response)

    async with _generating(
        bot,
        "$message:example.com",
        MessageTarget.resolve("!test:example.com", None, "$message:example.com"),
    ):
        await dispatch_reaction_durably(bot, room, reaction_event)

        # The response was NOT stopped — sender is disallowed
        await _assert_not_stopped(bot, "$message:example.com")
    # No confirmation message should have been sent
    send_response.assert_not_called()
