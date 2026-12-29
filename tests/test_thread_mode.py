"""Tests for thread_mode: room configuration and behavior."""

from __future__ import annotations

import asyncio
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from pydantic import ValidationError

from mindroom.commands.parsing import Command, CommandType
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, RouterConfig
from mindroom.constants import (
    PER_FIRE_THREAD_ROOT_EVENT_ID_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
    ROUTER_AGENT_NAME,
    SOURCE_KIND_KEY,
    resolve_runtime_paths,
    tracking_dir,
)
from mindroom.delivery_gateway import SendTextRequest
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.dispatch_source import HOOK_DISPATCH_SOURCE_KIND, SCHEDULED_SOURCE_KIND
from mindroom.entity_resolution import entity_identity_registry
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.matrix.conversation_hydration import HYDRATED_PROMPT_WINDOW_MESSAGES
from mindroom.matrix.conversation_reads import ConversationReader
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.matrix.thread_history_result import ThreadHistoryResult, thread_history_result
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix_content_keys import ROUTE_EVENT_TYPE
from mindroom.message_target import MessageTarget
from mindroom.room_settings import MODEL, THREAD_MODE, refresh_room_setting, resolve_room_setting
from mindroom.router.relay import execute_router_relay
from mindroom.routing_judgment import ResponderSelection
from mindroom.session_ids import create_session_id
from mindroom.streaming import _StreamingResponse, send_streaming_response
from mindroom.thread_utils import RoomMentionAnalysis
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.follow_ups import follow_up_event
from mindroom.turn_record import TurnRecord
from mindroom.turn_restrictions import TurnRestrictions
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.bot_helpers import make_test_agent_bot
from tests.journal_helpers import admit_dispatch_event
from tests.journal_membership_helpers import admit_room_membership

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.bot import AgentBot
    from mindroom.event_journal.models import ConversationPage

from tests.room_settings_helpers import RoomStateHomeserver, set_room_model_override
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
)
from tests.streaming_helpers import FakeReplyRecords
from tests.support.common import TEST_PASSWORD
from tests.support.delivery import delivered_matrix_event
from tests.support.turn_deps import (
    install_runtime_journal_support,
    sync_bot_runtime_state,
    unwrap_extracted_collaborator,
    wrap_extracted_collaborators,
)
from tests.support.turn_mocks import install_send_response_mock
from tests.threading_helpers import seed_thread_history


def _runtime_bound_config(config: Config, runtime_root: Path | None = None) -> Config:
    """Return a runtime-bound config for thread mode tests."""
    if runtime_root is None:
        runtime_root = Path(tempfile.mkdtemp())
    runtime_paths = resolve_runtime_paths(
        config_path=runtime_root / "config.yaml",
        storage_path=runtime_root / "mindroom_data",
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MINDROOM_NAMESPACE": "",
        },
    )
    return bind_runtime_paths(config, runtime_paths)


def _entity_thread_mode(config: Config, entity_name: str, *, room_id: str | None = None) -> str:
    """Resolve entity thread mode with the config's bound runtime context."""
    return config.get_entity_thread_mode(entity_name, runtime_paths_for(config), room_id=room_id)


def _agent_bot(
    *,
    config: Config,
    agent_user: AgentMatrixUser,
    rooms: list[str] | None = None,
) -> AgentBot:
    """Construct an agent bot with the test config's bound runtime context."""
    bot = make_test_agent_bot(
        config=config,
        agent_user=agent_user,
        runtime_paths=runtime_paths_for(config),
        rooms=[] if rooms is None else rooms,
    )
    install_runtime_journal_support(bot)
    wrap_extracted_collaborators(bot)
    return bot


def _matrix_room(
    room_id: str,
    *,
    name: str | None = None,
    members: tuple[str, ...] = (),
    members_synced: bool = True,
) -> nio.MatrixRoom:
    room = nio.MatrixRoom(room_id=room_id, own_user_id="@mindroom_test:localhost")
    room.name = name
    for member_id in members:
        room.add_member(member_id, None, None)
    room.members_synced = members_synced
    return room


def _install_static_logger_deps(bot: AgentBot, logger: MagicMock) -> None:
    """Rebuild extracted collaborators with one fixed logger dependency."""
    resolver = replace(
        unwrap_extracted_collaborator(bot._conversation_resolver),
        deps=replace(unwrap_extracted_collaborator(bot._conversation_resolver).deps, logger=logger),
    )
    normalizer = replace(
        unwrap_extracted_collaborator(bot._inbound_turn_normalizer),
        deps=replace(unwrap_extracted_collaborator(bot._inbound_turn_normalizer).deps, logger=logger),
    )
    state_writer = replace(
        unwrap_extracted_collaborator(bot._conversation_state_writer),
        deps=replace(unwrap_extracted_collaborator(bot._conversation_state_writer).deps, logger=logger),
    )
    bot._conversation_resolver = resolver
    bot._inbound_turn_normalizer = normalizer
    bot._conversation_state_writer = state_writer
    wrap_extracted_collaborators(
        bot,
        "_conversation_resolver",
        "_inbound_turn_normalizer",
        "_conversation_state_writer",
    )


def _streaming_response(
    config: Config,
    *,
    room_id: str,
    reply_to_event_id: str | None,
    thread_id: str | None,
    room_mode: bool = False,
    latest_thread_event_id: str | None = None,
    records: FakeReplyRecords | None = None,
) -> _StreamingResponse:
    """Construct a streaming response with the explicit runtime bound to the test config."""
    return _StreamingResponse(
        provenance=UNRESTRICTED_OUTPUT,
        target=MessageTarget.resolve(room_id, thread_id, reply_to_event_id, room_mode=room_mode),
        config=config,
        runtime_paths=runtime_paths_for(config),
        latest_thread_event_id=latest_thread_event_id,
        **(records if records is not None else FakeReplyRecords()).hooks(),
    )


@pytest.fixture
def room_mode_config() -> Config:
    """Config with one agent in room mode and one in default thread mode."""
    return _runtime_bound_config(
        Config(
            agents={
                "assistant": AgentConfig(
                    display_name="Assistant",
                    rooms=["!room:localhost"],
                    thread_mode="room",
                ),
                "coder": AgentConfig(
                    display_name="Coder",
                    rooms=["!room:localhost"],
                ),
            },
            teams={},
            room_models={},
            models={"default": ModelConfig(provider="ollama", id="test-model")},
            router=RouterConfig(model="default"),
        ),
    )


@pytest.fixture
def assistant_user() -> AgentMatrixUser:
    """Create a mock assistant agent user in room mode."""
    return AgentMatrixUser(
        agent_name="assistant",
        password=TEST_PASSWORD,
        display_name="Assistant",
        user_id="@mindroom_assistant:localhost",
    )


@pytest.fixture
def coder_user() -> AgentMatrixUser:
    """Create a mock coder agent user in default thread mode."""
    return AgentMatrixUser(
        agent_name="coder",
        password=TEST_PASSWORD,
        display_name="Coder",
        user_id="@mindroom_coder:localhost",
    )


class TestThreadModeConfig:
    """Test thread_mode config parsing."""

    def test_default_thread_mode_is_thread(self) -> None:
        """Default thread_mode should be 'thread'."""
        agent = AgentConfig(display_name="Test")
        assert agent.thread_mode == "thread"

    def test_thread_mode_room(self) -> None:
        """Setting thread_mode to 'room' should work."""
        agent = AgentConfig(display_name="Test", thread_mode="room")
        assert agent.thread_mode == "room"

    def test_thread_mode_thread_explicit(self) -> None:
        """Explicitly setting thread_mode to 'thread' should work."""
        agent = AgentConfig(display_name="Test", thread_mode="thread")
        assert agent.thread_mode == "thread"

    def test_invalid_thread_mode_rejected(self) -> None:
        """Invalid thread_mode values should be rejected by Pydantic."""
        with pytest.raises(ValidationError):
            AgentConfig(display_name="Test", thread_mode="invalid")

    def test_room_thread_modes_override(self) -> None:
        """Per-room thread mode overrides should parse and persist."""
        agent = AgentConfig(
            display_name="Test",
            thread_mode="thread",
            room_thread_modes={"lobby": "room", "!room:localhost": "thread"},
        )
        assert agent.room_thread_modes == {"lobby": "room", "!room:localhost": "thread"}

    def test_invalid_room_thread_mode_rejected(self) -> None:
        """Invalid room_thread_modes values should be rejected by Pydantic."""
        with pytest.raises(ValidationError):
            AgentConfig(display_name="Test", room_thread_modes={"lobby": "invalid"})


class TestConfigThreadModeResolution:
    """Test thread-mode resolution for non-agent entities."""

    def test_agent_uses_room_override_for_matching_room(self) -> None:
        """Agent should honor room-specific thread mode overrides."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "assistant": AgentConfig(
                        display_name="Assistant",
                        thread_mode="thread",
                        room_thread_modes={"!room:localhost": "room"},
                    ),
                },
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
        )
        assert _entity_thread_mode(config, "assistant", room_id="!room:localhost") == "room"
        assert _entity_thread_mode(config, "assistant", room_id="!other:localhost") == "thread"

    def test_router_inherits_uniform_room_mode(self) -> None:
        """Router should use room mode when all configured agents use room mode."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "assistant": AgentConfig(display_name="Assistant", thread_mode="room"),
                    "coder": AgentConfig(display_name="Coder", thread_mode="room"),
                },
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
        )
        assert _entity_thread_mode(config, ROUTER_AGENT_NAME) == "room"

    def test_team_uses_member_mode_when_uniform(self) -> None:
        """Team should inherit room mode when all member agents are room mode."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "assistant": AgentConfig(display_name="Assistant", thread_mode="room"),
                    "coder": AgentConfig(display_name="Coder", thread_mode="room"),
                },
                teams={
                    "ops": TeamConfig(
                        display_name="Ops Team",
                        role="Operations",
                        agents=["assistant", "coder"],
                    ),
                },
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
        )
        assert _entity_thread_mode(config, "ops") == "room"

    def test_team_defaults_to_thread_when_members_mixed(self) -> None:
        """Team should default to thread mode when member modes differ."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "assistant": AgentConfig(display_name="Assistant", thread_mode="room"),
                    "coder": AgentConfig(display_name="Coder", thread_mode="thread"),
                },
                teams={
                    "ops": TeamConfig(
                        display_name="Ops Team",
                        role="Operations",
                        agents=["assistant", "coder"],
                    ),
                },
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
        )
        assert _entity_thread_mode(config, "ops") == "thread"

    def test_team_uses_room_specific_member_modes(self) -> None:
        """Team should resolve member modes with room-specific overrides."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "assistant": AgentConfig(
                        display_name="Assistant",
                        thread_mode="thread",
                        room_thread_modes={"!room:localhost": "room"},
                    ),
                    "coder": AgentConfig(
                        display_name="Coder",
                        thread_mode="thread",
                        room_thread_modes={"!room:localhost": "room"},
                    ),
                },
                teams={
                    "ops": TeamConfig(
                        display_name="Ops Team",
                        role="Operations",
                        agents=["assistant", "coder"],
                    ),
                },
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
        )
        assert _entity_thread_mode(config, "ops", room_id="!room:localhost") == "room"
        assert _entity_thread_mode(config, "ops", room_id="!other:localhost") == "thread"

    def test_router_uses_room_specific_modes_for_room_agents(self) -> None:
        """Router should resolve mode from agents configured for the active room."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "assistant": AgentConfig(
                        display_name="Assistant",
                        rooms=["!room:localhost"],
                        thread_mode="thread",
                        room_thread_modes={"!room:localhost": "room"},
                    ),
                    "coder": AgentConfig(
                        display_name="Coder",
                        rooms=["!other:localhost"],
                        thread_mode="thread",
                    ),
                },
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
        )
        assert _entity_thread_mode(config, ROUTER_AGENT_NAME, room_id="!room:localhost") == "room"

    def test_router_uses_team_room_agents_for_room_mode_resolution(self) -> None:
        """Router should include agents brought into a room via team room mapping."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "assistant": AgentConfig(
                        display_name="Assistant",
                        thread_mode="thread",
                        room_thread_modes={"!team-room:localhost": "room"},
                    ),
                    "coder": AgentConfig(
                        display_name="Coder",
                        rooms=["!other:localhost"],
                        thread_mode="thread",
                    ),
                },
                teams={
                    "ops": TeamConfig(
                        display_name="Ops Team",
                        role="Operations",
                        agents=["assistant"],
                        rooms=["!team-room:localhost"],
                    ),
                },
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
        )
        assert _entity_thread_mode(config, ROUTER_AGENT_NAME, room_id="!team-room:localhost") == "room"


class TestRouterHandoffThreadMode:
    """Test router handoff replies follow the suggested entity's thread mode."""

    @pytest.fixture
    def router_user(self) -> AgentMatrixUser:
        """Create a mock router user."""
        return AgentMatrixUser(
            agent_name=ROUTER_AGENT_NAME,
            password=TEST_PASSWORD,
            display_name="Router",
            user_id="@mindroom_router:localhost",
        )

    @staticmethod
    def _routing_event() -> MagicMock:
        event = MagicMock(spec=nio.RoomMessageText)
        event.sender = "@user:localhost"
        event.body = "Help me"
        event.event_id = "$user_event"
        event.server_timestamp = 1000
        event.source = {
            "event_id": "$user_event",
            "sender": "@user:localhost",
            "type": "m.room.message",
            "content": {"body": "Help me", "msgtype": "m.text"},
        }
        return event

    @pytest.mark.asyncio
    async def test_router_handoff_uses_suggested_room_mode(
        self,
        room_mode_config: Config,
        router_user: AgentMatrixUser,
    ) -> None:
        """A route to a room-mode agent names no thread, so that agent answers in the room, and carries the text."""
        bot = _agent_bot(config=room_mode_config, agent_user=router_user)
        bot.client = AsyncMock()
        captured_content: dict[str, object] = {}

        async def mock_send(_client: object, _room_id: str, content: dict, **_kwargs: object) -> object:
            captured_content.clear()
            captured_content.update(content)
            return delivered_matrix_event("$reply", content)

        room = _matrix_room(
            "!room:localhost",
            members=("@mindroom_assistant:localhost", "@mindroom_coder:localhost"),
        )

        # Mixed agent modes keep the router itself in thread mode.
        assert _entity_thread_mode(bot.config, ROUTER_AGENT_NAME, room_id=room.room_id) == "thread"

        with (
            patch(
                "mindroom.router.relay.suggest_responder_for_message",
                AsyncMock(return_value=ResponderSelection("assistant")),
            ),
            patch("mindroom.delivery_gateway.send_message_outcome", side_effect=mock_send),
            patch(
                "mindroom.matrix.conversation_reads.ConversationReader.latest_thread_event_id",
                new_callable=AsyncMock,
            ) as mock_get_latest,
        ):
            await execute_router_relay(
                bot._turn_dispatcher.deps,
                room,
                self._routing_event(),
                [],
                "$thread_root",
                requester_user_id="@user:localhost",
                restrictions=TurnRestrictions(),
            )
        mock_get_latest.assert_not_called()
        assert captured_content[ROUTE_EVENT_TYPE] == {
            "entity": "@mindroom_assistant:localhost",
            "event_ids": ["$user_event"],
            "has_media": False,
        }
        # An agent that answers in the room reads no conversation, so its route brings the person's text.
        assert captured_content["body"] == "Help me"

    @pytest.mark.asyncio
    async def test_router_handoff_uses_suggested_thread_mode(
        self,
        room_mode_config: Config,
        router_user: AgentMatrixUser,
    ) -> None:
        """A route to a thread-mode agent names the thread its answer belongs in."""
        bot = _agent_bot(config=room_mode_config, agent_user=router_user)
        bot.client = AsyncMock()
        captured_content: dict[str, object] = {}

        async def mock_send(_client: object, _room_id: str, content: dict, **_kwargs: object) -> object:
            captured_content.clear()
            captured_content.update(content)
            return delivered_matrix_event("$reply", content)

        room = _matrix_room(
            "!room:localhost",
            members=("@mindroom_assistant:localhost", "@mindroom_coder:localhost"),
        )

        with (
            patch(
                "mindroom.router.relay.suggest_responder_for_message",
                AsyncMock(return_value=ResponderSelection("coder")),
            ),
            patch("mindroom.delivery_gateway.send_message_outcome", side_effect=mock_send),
            patch(
                "mindroom.matrix.conversation_reads.ConversationReader.latest_thread_event_id",
                new_callable=AsyncMock,
                return_value="$latest",
            ) as mock_get_latest,
        ):
            await execute_router_relay(
                bot._turn_dispatcher.deps,
                room,
                self._routing_event(),
                [],
                "$thread_root",
                requester_user_id="@user:localhost",
                restrictions=TurnRestrictions(),
            )
        mock_get_latest.assert_not_called()
        assert captured_content[ROUTE_EVENT_TYPE] == {
            "entity": "@mindroom_coder:localhost",
            "event_ids": ["$user_event"],
            "has_media": False,
            "thread_id": "$thread_root",
        }
        # The route carries the steward's prompt for the turn, whatever the thread shows its responder.
        assert captured_content["body"] == "Help me"


class TestCreateSessionIdWithNoneThread:
    """Verify create_session_id returns room-level ID when thread_id=None."""

    def test_room_level_session(self) -> None:
        """When thread_id is None, session_id should be just the room_id."""
        session_id = create_session_id("!room:localhost", None)
        assert session_id == "!room:localhost"

    def test_thread_level_session(self) -> None:
        """When thread_id is set, session_id should include it."""
        session_id = create_session_id("!room:localhost", "$thread123")
        assert session_id == "!room:localhost:$thread123"

    def test_room_level_session_keeps_room_id_with_colons(self) -> None:
        """Room-level sessions should preserve room ids containing colons."""
        room_id = "!room:with:colons:localhost"
        session_id = create_session_id(room_id, None)

        assert session_id == room_id

    def test_thread_level_session_keeps_event_id_with_dollars(self) -> None:
        """Thread-level sessions should preserve Matrix event ids containing dollars."""
        room_id = "!room:with:colons:localhost"
        thread_id = "$thread$with$dollars:localhost"
        session_id = create_session_id(room_id, thread_id)

        assert session_id == f"{room_id}:{thread_id}"

    def test_message_target_room_mode_reuses_room_level_session_format(self) -> None:
        """Room-mode MessageTarget sessions should match create_session_id(None)."""
        target = MessageTarget.resolve(
            room_id="!room:localhost",
            thread_id="$thread123",
            reply_to_event_id="$event456",
            room_mode=True,
        )
        assert target.source_thread_id is None
        assert target.resolved_thread_id is None
        assert target.session_id == create_session_id("!room:localhost", None)

    def test_message_target_thread_session_uses_canonical_format(self) -> None:
        """Thread-mode MessageTarget sessions should use the canonical persisted format."""
        room_id = "!room:with:colons:localhost"
        thread_id = "$thread$with$dollars:localhost"

        target = MessageTarget.resolve(
            room_id=room_id,
            thread_id=thread_id,
            reply_to_event_id="$event456",
        )

        assert target.session_id == create_session_id(room_id, thread_id)

    def test_message_target_plain_reply_keeps_room_level_session(self) -> None:
        """Plain reply targets should not derive thread or session identity."""
        target = MessageTarget.resolve(
            room_id="!room:localhost",
            thread_id=None,
            reply_to_event_id="$event456",
            room_mode=False,
        )
        assert target.reply_to_event_id == "$event456"
        assert target.resolved_thread_id is None
        assert target.session_id == create_session_id("!room:localhost", None)

    def test_tool_runtime_context_keeps_room_mode_target_provenance(self) -> None:
        """Room-mode runtime targets should retain raw provenance only under the source-thread field."""
        config = _runtime_bound_config(
            Config(
                agents={},
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
        )
        runtime_context = make_test_tool_runtime_context(
            agent_name="assistant",
            target=MessageTarget(
                room_id="!room:localhost",
                source_thread_id="$raw-thread",
                resolved_thread_id=None,
                reply_to_event_id="$event456",
                session_id=create_session_id("!room:localhost", None),
            ),
            requester_id="@user:localhost",
            client=AsyncMock(),
            config=config,
            runtime_paths=runtime_paths_for(config),
            relations=make_relation_lookup(),
            conversation_reader=make_conversation_reader_mock(),
        )

        target = runtime_context.target

        assert target.source_thread_id == "$raw-thread"
        assert target.resolved_thread_id is None
        assert target.is_room_mode is True


class TestRoomModeThreadDecision:
    """Test the thread decision and context skip thread derivation in room mode."""

    @pytest.mark.asyncio
    async def test_room_mode_skips_derive(
        self,
        room_mode_config: Config,
        assistant_user: AgentMatrixUser,
    ) -> None:
        """In room mode, a threaded message is decided room-level and gets empty thread context."""
        bot = _agent_bot(config=room_mode_config, agent_user=assistant_user)
        bot.client = MagicMock()

        room = _matrix_room("!room:localhost", name="Test Room")

        event = MagicMock(spec=nio.RoomMessageText)
        event.event_id = "$event123"
        event.server_timestamp = 1000
        event.sender = "@user:localhost"
        event.source = {
            "event_id": "$event123",
            "sender": "@user:localhost",
            "content": {
                "body": "hello",
                "msgtype": "m.text",
                "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread123"},
            },
            "type": "m.room.message",
        }

        with patch("mindroom.conversation_resolver.analyze_message_mentions", return_value=RoomMentionAnalysis.empty()):
            thread_id = await bot._conversation_resolver.coalescing_thread_id(room, event)
            ctx = await bot._conversation_resolver.extract_dispatch_context(room, event, thread_id=thread_id)

        assert thread_id is None
        assert ctx.is_thread is False
        assert ctx.thread_id is None
        assert ctx.thread_history == ()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kept", ["room-state", "older-runtimes-files", "unreadable-room"])
    async def test_the_first_events_after_a_restart_are_dispatched_after_the_rooms_settings_are_read(
        self,
        room_mode_config: Config,
        coder_user: AgentMatrixUser,
        monkeypatch: pytest.MonkeyPatch,
        kept: str,
    ) -> None:
        """After a restart the runtime has no copy of a room's settings, and its restoration may still run.

        Every event is dispatched after the room's settings were read, so the first message, the first edit and the
        first command all see the room's thread mode and model. Overrides an older runtime stored in files move into
        the room on that read, through the room's steward. A read that hangs is given up in time, and the events go
        on by the configured mode as before.
        """
        monkeypatch.setattr("mindroom.room_settings._REQUEST_TIMEOUT_SECONDS", 0.05)
        bot = _agent_bot(config=room_mode_config, agent_user=coder_user)
        paths, room_id = bot.runtime_paths, "!room:localhost"
        homeserver = RoomStateHomeserver()
        bot.client = homeserver.client()
        monkeypatch.setattr(bot.orchestrator, "room_steward", lambda _room_id: bot)
        settings = {"thread_mode": "room", "model": "default"}
        if kept == "older-runtimes-files":
            for setting in (THREAD_MODE, MODEL):
                record = {room_id: {setting.legacy_field: settings[setting.key]}}
                (tracking_dir(paths) / setting.legacy_filename).write_text(json.dumps(record))
        else:
            homeserver.events.update(
                {(ROOM_SETTINGS_EVENT_TYPE, key): {"value": value} for key, value in settings.items()},
            )
        never = asyncio.Event()

        async def hangs(*_args: object, **_kwargs: object) -> None:
            await never.wait()

        if kept == "unreadable-room":
            bot.client.room_get_state_event.side_effect = hangs
        seen: list[tuple[bool, str | None]] = []

        async def on_message(room: nio.MatrixRoom, _event: nio.RoomMessageFormatted) -> TurnDispatchOutcome:
            seen.append(
                (
                    bot._conversation_resolver.room_is_one_conversation(room.room_id),
                    resolve_room_setting(MODEL, paths, room.room_id),
                ),
            )
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED

        bot._journal_dispatcher.callbacks = replace(bot._journal_dispatcher.callbacks, on_message=on_message)
        room = _matrix_room(room_id, name="Test Room")
        edit = {
            "m.new_content": {"msgtype": "m.text", "body": "hi"},
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$0"},
        }
        for index, content in enumerate(({}, edit, {"body": "!compact"})):
            event = nio.RoomMessageText.from_dict(
                {
                    "type": "m.room.message",
                    "event_id": f"${index}:localhost",
                    "sender": "@user:localhost",
                    "origin_server_ts": index + 1,
                    "content": {"msgtype": "m.text", "body": "hello"} | content,
                },
            )
            await admit_dispatch_event(bot._journal_dispatcher, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)

        async with asyncio.timeout(5):
            await bot._journal_dispatcher.drain_once()

        assert seen == [(False, None) if kept == "unreadable-room" else (True, "default")] * 3
        if kept == "older-runtimes-files":
            assert homeserver.events[ROOM_SETTINGS_EVENT_TYPE, "thread_mode"] == {"value": "room"}
            assert homeserver.events[ROOM_SETTINGS_EVENT_TYPE, "model"] == {"value": "default"}

    @pytest.mark.asyncio
    async def test_a_follow_up_runs_after_the_rooms_settings_are_read_and_what_stops_work_waits_for_no_read(
        self,
        room_mode_config: Config,
        coder_user: AgentMatrixUser,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A follow-up pending over a restart starts a model run, so it too finds the room's model read.

        A redaction and a request to cancel jobs use no setting, so neither waits for the room to answer.
        """
        bot = _agent_bot(config=room_mode_config, agent_user=coder_user)
        paths, room_id = bot.runtime_paths, "!room:localhost"
        homeserver = RoomStateHomeserver()
        bot.client = homeserver.client()
        monkeypatch.setattr(bot.orchestrator, "room_steward", lambda _room_id: bot)
        homeserver.events[ROOM_SETTINGS_EVENT_TYPE, "model"] = {"value": "default"}
        seen: list[tuple[str, int, str | None]] = []

        def sees(what: str) -> None:
            reads = bot.client.room_get_state_event.await_count
            seen.append((what, reads, resolve_room_setting(MODEL, paths, room_id)))

        async def on_stop(_room: nio.MatrixRoom, event: nio.Event) -> None:
            sees(event.source["type"])

        async def on_runtime_source(_event: object) -> None:
            sees("follow-up")

        bot._journal_dispatcher.callbacks = replace(
            bot._journal_dispatcher.callbacks,
            on_redaction=on_stop,
            on_job_cancel=on_stop,
            on_runtime_source=on_runtime_source,
        )
        room = _matrix_room(room_id, name="Test Room")
        stops = (
            ("m.room.redaction", {"redacts": "$0"}, EventKind.REDACTION),
            ("io.mindroom.background_job_cancel", {"content": {"all": True}}, EventKind.JOB_CANCEL),
        )
        for index, (event_type, fields, kind) in enumerate(stops):
            source = {"type": event_type, "event_id": f"${index}:localhost", "sender": "@user:localhost"}
            event = nio.Event.parse_event({"origin_server_ts": index + 1, "content": {}} | source | fields)
            await admit_dispatch_event(bot._journal_dispatcher, room, event, kind, EventClass.ACTIONABLE)
        async with asyncio.timeout(5):
            await bot._journal_dispatcher.drain_once()
        key = ConversationKey(bot.agent_name, room_id, None, "@user:localhost", silent=False)
        await bot.journal_principal().admit(
            follow_up_event(key, "job-follow-up:1", sender_id=bot.matrix_id.full_id, now_ms=3),
        )
        async with asyncio.timeout(5):
            await bot._journal_dispatcher.drain_once()

        assert seen == [
            ("m.room.redaction", 0, None),
            ("io.mindroom.background_job_cancel", 0, None),
            ("follow-up", 3, "default"),
        ]

    @pytest.mark.asyncio
    async def test_a_bot_that_left_a_room_reads_none_of_its_settings(
        self,
        room_mode_config: Config,
        coder_user: AgentMatrixUser,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A bot that left is shown the room as it left it, without a setting a moderator made since.

        So the reaction it still owes is handled by the override an older runtime stored, which stays in its file:
        nothing is read, confirmed or moved into the room over the moderator's setting.
        """
        bot = _agent_bot(config=room_mode_config, agent_user=coder_user)
        paths, room_id = bot.runtime_paths, "!room:localhost"
        homeserver = RoomStateHomeserver()
        bot.client = homeserver.client()
        monkeypatch.setattr(bot.orchestrator, "room_steward", lambda _room_id: bot)
        legacy = tracking_dir(paths) / THREAD_MODE.legacy_filename
        legacy.write_text(json.dumps({room_id: {THREAD_MODE.legacy_field: "room"}}))
        seen: list[str | None] = []

        async def on_reaction(room: nio.MatrixRoom, _event: nio.ReactionEvent) -> TurnDispatchOutcome:
            seen.append(resolve_room_setting(THREAD_MODE, paths, room.room_id))
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED

        bot._journal_dispatcher.callbacks = replace(bot._journal_dispatcher.callbacks, on_reaction=on_reaction)
        await admit_room_membership(bot.journal_principal(), room_id, "join")
        reaction = nio.Event.parse_event(
            {
                "type": "m.reaction",
                "event_id": "$reaction:localhost",
                "sender": "@user:localhost",
                "origin_server_ts": 1,
                "content": {"m.relates_to": {"rel_type": "m.annotation", "event_id": "$0", "key": "OK"}},
            },
        )
        room = _matrix_room(room_id, name="Test Room")
        await admit_dispatch_event(bot._journal_dispatcher, room, reaction, EventKind.REACTION, EventClass.ACTIONABLE)
        await admit_room_membership(bot.journal_principal(), room_id, "leave")

        async with asyncio.timeout(5):
            await bot._journal_dispatcher.drain_once()

        assert seen == ["room"]
        bot.client.room_get_state_event.assert_not_awaited()
        bot.client.room_put_state.assert_not_awaited()
        assert json.loads(legacy.read_text()) == {room_id: {THREAD_MODE.legacy_field: "room"}}

    @pytest.mark.asyncio
    async def test_a_bot_that_left_a_room_takes_none_of_its_setting_events(
        self,
        room_mode_config: Config,
        coder_user: AgentMatrixUser,
    ) -> None:
        """The last events sync shows a bot that left can be older than what the room's other bots know.

        It takes no setting from them and does not read the room, which it would see as it left it. So what a bot
        in the room read stays the runtime's copy, confirmed, and that bot's next read asks the room nothing.
        """
        bot = _agent_bot(config=room_mode_config, agent_user=coder_user)
        paths, room_id = bot.runtime_paths, "!room:localhost"
        as_it_left = RoomStateHomeserver()
        as_it_left.events[ROOM_SETTINGS_EVENT_TYPE, "model"] = {"value": "old"}
        bot.client = as_it_left.client()
        set_room_model_override(paths, room_id=room_id, model_name="new")
        await admit_room_membership(bot.journal_principal(), room_id, "join")
        await admit_room_membership(bot.journal_principal(), room_id, "leave")
        older = nio.UnknownEvent.from_dict(
            {
                "type": ROOM_SETTINGS_EVENT_TYPE,
                "state_key": "model",
                "content": {"value": "old"},
                "event_id": "$old:localhost",
                "sender": "@user:localhost",
                "origin_server_ts": 1,
            },
        )

        await bot._on_room_state_event(_matrix_room(room_id, name="Test Room"), older)
        await asyncio.sleep(0)

        assert resolve_room_setting(MODEL, paths, room_id) == "new"
        bot.client.room_get_state_event.assert_not_awaited()
        in_room = RoomStateHomeserver().client()
        assert await refresh_room_setting(MODEL, in_room, paths, room_id, put_state=None) == (True, "new")
        in_room.room_get_state_event.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_room_override_skips_derive_only_for_matching_room(
        self,
        assistant_user: AgentMatrixUser,
    ) -> None:
        """Room-specific mode overrides should only affect matching rooms."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "assistant": AgentConfig(
                        display_name="Assistant",
                        rooms=["!room:localhost", "!other:localhost"],
                        thread_mode="thread",
                        room_thread_modes={"!room:localhost": "room"},
                    ),
                },
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
        )
        bot = _agent_bot(config=config, agent_user=assistant_user)
        bot.client = MagicMock()

        room = _matrix_room("!room:localhost", name="Room Override")

        other_room = _matrix_room("!other:localhost", name="No Override")

        event = MagicMock(spec=nio.RoomMessageText)
        event.event_id = "$event123"
        event.server_timestamp = 1000
        event.sender = "@user:localhost"
        event.source = {
            "event_id": "$event123",
            "sender": "@user:localhost",
            "content": {
                "body": "hello",
                "msgtype": "m.text",
                "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread123"},
            },
            "type": "m.room.message",
        }

        assert await bot._conversation_resolver.coalescing_thread_id(room, event) is None
        assert await bot._conversation_resolver.coalescing_thread_id(other_room, event) == "$thread123"

    def test_hot_reloaded_bot_uses_updated_thread_mode_without_restart(
        self,
        assistant_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Swapping bot.config should immediately change resolver thread targeting."""
        initial_config = _runtime_bound_config(
            Config(
                agents={
                    "assistant": AgentConfig(
                        display_name="Assistant",
                        rooms=["!room:localhost"],
                        thread_mode="thread",
                    ),
                },
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
            tmp_path,
        )
        updated_config = _runtime_bound_config(
            Config(
                agents={
                    "assistant": AgentConfig(
                        display_name="Assistant",
                        rooms=["!room:localhost"],
                        thread_mode="room",
                    ),
                },
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
            tmp_path,
        )
        bot = _agent_bot(config=initial_config, agent_user=assistant_user)

        threaded_target = bot._conversation_resolver.build_message_target(
            room_id="!room:localhost",
            thread_id="$thread123",
            reply_to_event_id="$event123",
        )
        bot.orchestrator.config = updated_config
        sync_bot_runtime_state(bot)
        room_mode_target = bot._conversation_resolver.build_message_target(
            room_id="!room:localhost",
            thread_id="$thread123",
            reply_to_event_id="$event123",
            event_source={
                "event_id": "$event123",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "type": "m.room.message",
                "content": {"body": "Hello", "msgtype": "m.text"},
            },
        )

        assert threaded_target.resolved_thread_id == "$thread123"
        assert room_mode_target.source_thread_id is None
        assert room_mode_target.resolved_thread_id is None

    def test_build_message_target_plain_reply_does_not_infer_thread_identity(
        self,
        assistant_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Resolver target building should keep plain replies out of thread/session routing."""
        config = _runtime_bound_config(
            Config(
                agents={"assistant": AgentConfig(display_name="Assistant", rooms=["!room:localhost"])},
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
            tmp_path,
        )
        bot = _agent_bot(config=config, agent_user=assistant_user)

        target = bot._conversation_resolver.build_message_target(
            room_id="!room:localhost",
            thread_id=None,
            reply_to_event_id="$reply-event:localhost",
            event_source={
                "content": {
                    "body": "plain reply",
                    "msgtype": "m.text",
                    "m.relates_to": {"m.in_reply_to": {"event_id": "$target:localhost"}},
                },
                "event_id": "$reply-event:localhost",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "room_id": "!room:localhost",
                "type": "m.room.message",
            },
        )

        assert target.reply_to_event_id == "$reply-event:localhost"
        assert target.resolved_thread_id is None
        assert target.session_id == create_session_id("!room:localhost", None)

    def test_build_message_target_new_thread_root_uses_live_event_without_history_proof(
        self,
        assistant_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """New root replies should route from the live event without thread-history proof."""
        config = _runtime_bound_config(
            Config(
                agents={"assistant": AgentConfig(display_name="Assistant", rooms=["!room:localhost"])},
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
            tmp_path,
        )
        bot = _agent_bot(config=config, agent_user=assistant_user)

        target = bot._conversation_resolver.build_message_target(
            room_id="!room:localhost",
            thread_id=None,
            reply_to_event_id="$new-root:localhost",
            event_source={
                "content": {"body": "voice note", "msgtype": "m.audio"},
                "event_id": "$new-root:localhost",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "room_id": "!room:localhost",
                "type": "m.room.message",
            },
        )

        assert target.reply_to_event_id == "$new-root:localhost"
        assert target.source_thread_id is None
        assert target.resolved_thread_id == "$new-root:localhost"
        assert target.session_id == create_session_id("!room:localhost", "$new-root:localhost")

    @pytest.mark.asyncio
    async def test_extract_dispatch_context_uses_strict_history_after_degraded_dispatch_read(
        self,
        assistant_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Degraded proven-thread dispatch reads should strict-refill before prompt preparation."""
        config = _runtime_bound_config(
            Config(
                agents={"assistant": AgentConfig(display_name="Assistant", rooms=["!room:localhost"])},
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
            tmp_path,
        )
        bot = _agent_bot(config=config, agent_user=assistant_user)
        bot.client = AsyncMock()
        room = _matrix_room("!room:localhost")
        event = nio.RoomMessageText.from_dict(
            {
                "content": {
                    "body": "follow up",
                    "msgtype": "m.text",
                    "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread-root:localhost"},
                },
                "event_id": "$event:localhost",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "room_id": room.room_id,
                "type": "m.room.message",
            },
        )
        seeded = [
            ResolvedVisibleMessage.synthetic(
                sender="@assistant:localhost",
                body="prior reply",
                event_id="$reply:localhost",
                thread_id="$thread-root:localhost",
            ),
        ]
        # The thread's content is known but the conversation was never
        # hydrated, so the dispatch read reports itself degraded and the
        # resolver must fall back to a strict read before the prompt is built.
        await seed_thread_history(
            bot,
            room_id=room.room_id,
            thread_id="$thread-root:localhost",
            messages=seeded,
            hydrated=False,
        )
        strict_history = thread_history_result(seeded, is_full_history=True)
        strict_page = await bot._journal_store.principal(bot._journal_principal_id).read_conversation(
            room_id=room.room_id,
            thread_id="$thread-root:localhost",
            limit=HYDRATED_PROMPT_WINDOW_MESSAGES,
        )

        with patch.object(
            ConversationReader,
            "read_strict",
            new=AsyncMock(return_value=strict_page),
        ) as mock_strict_history:
            context = await bot._conversation_resolver.extract_dispatch_context(
                room,
                event,
                thread_id="$thread-root:localhost",
            )

        assert context.is_thread is True
        assert context.thread_id == "$thread-root:localhost"
        assert context.thread_history == strict_history
        assert context.requires_model_history_refresh is False
        mock_strict_history.assert_awaited_once_with(
            room_id=room.room_id,
            thread_id="$thread-root:localhost",
            limit=HYDRATED_PROMPT_WINDOW_MESSAGES,
        )

    @pytest.mark.parametrize("relation_type", ["m.replace", "m.annotation", "m.reference"])
    def test_build_message_target_plain_reply_relation_does_not_infer_thread_identity(
        self,
        assistant_user: AgentMatrixUser,
        tmp_path: Path,
        relation_type: str,
    ) -> None:
        """Edits, reactions, and references to plain replies must stay room-scoped."""
        config = _runtime_bound_config(
            Config(
                agents={"assistant": AgentConfig(display_name="Assistant", rooms=["!room:localhost"])},
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
            tmp_path,
        )
        bot = _agent_bot(config=config, agent_user=assistant_user)

        target = bot._conversation_resolver.build_message_target(
            room_id="!room:localhost",
            thread_id=None,
            reply_to_event_id="$relation-event:localhost",
            event_source={
                "content": {
                    "body": "relation on plain reply",
                    "msgtype": "m.text",
                    "m.relates_to": {
                        "rel_type": relation_type,
                        "event_id": "$plain-reply:localhost",
                    },
                },
                "event_id": "$relation-event:localhost",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "room_id": "!room:localhost",
                "type": "m.room.message",
            },
        )

        assert target.reply_to_event_id == "$relation-event:localhost"
        assert target.resolved_thread_id is None
        assert target.session_id == create_session_id("!room:localhost", None)

    @pytest.mark.parametrize("source_kind", [SCHEDULED_SOURCE_KIND, HOOK_DISPATCH_SOURCE_KIND])
    def test_build_message_target_scheduled_root_starts_per_fire_thread_in_room_mode(
        self,
        room_mode_config: Config,
        assistant_user: AgentMatrixUser,
        source_kind: str,
    ) -> None:
        """A trusted scheduled fire or automation prompt roots its own thread and session even in room mode."""
        bot = _agent_bot(config=room_mode_config, agent_user=assistant_user)
        registry = entity_identity_registry(room_mode_config, runtime_paths_for(room_mode_config))

        target = bot._conversation_resolver.build_message_target(
            room_id="!room:localhost",
            thread_id=None,
            reply_to_event_id="$scheduled-fire:localhost",
            event_source={
                "content": {
                    "body": "Kick off the weekly report",
                    "msgtype": "m.text",
                    SOURCE_KIND_KEY: source_kind,
                    PER_FIRE_THREAD_ROOT_KEY: True,
                },
                "event_id": "$scheduled-fire:localhost",
                "sender": registry.current_id("assistant").full_id,
                "origin_server_ts": 1234567890,
                "room_id": "!room:localhost",
                "type": "m.room.message",
            },
        )

        assert target.resolved_thread_id == "$scheduled-fire:localhost"
        assert target.session_id == create_session_id("!room:localhost", "$scheduled-fire:localhost")

    def test_build_message_target_automation_follow_up_stays_in_its_thread_in_room_mode(
        self,
        room_mode_config: Config,
        assistant_user: AgentMatrixUser,
    ) -> None:
        """An automation's follow-up prompt in its thread keeps that thread's session even in room mode."""
        bot = _agent_bot(config=room_mode_config, agent_user=assistant_user)
        registry = entity_identity_registry(room_mode_config, runtime_paths_for(room_mode_config))

        target = bot._conversation_resolver.build_message_target(
            room_id="!room:localhost",
            thread_id=None,
            reply_to_event_id="$recheck:localhost",
            event_source={
                "content": {
                    "body": "Re-check your change",
                    "msgtype": "m.text",
                    "m.relates_to": {"rel_type": "m.thread", "event_id": "$prompt:localhost"},
                    SOURCE_KIND_KEY: HOOK_DISPATCH_SOURCE_KIND,
                    PER_FIRE_THREAD_ROOT_KEY: True,
                },
                "event_id": "$recheck:localhost",
                "sender": registry.current_id("assistant").full_id,
                "origin_server_ts": 1234567890,
                "room_id": "!room:localhost",
                "type": "m.room.message",
            },
        )

        assert target.resolved_thread_id == "$prompt:localhost"
        assert target.session_id == create_session_id("!room:localhost", "$prompt:localhost")

    def test_build_message_target_untrusted_scheduled_marker_keeps_room_mode(
        self,
        room_mode_config: Config,
        assistant_user: AgentMatrixUser,
    ) -> None:
        """A scheduled source-kind marker from a non-managed sender must not force a thread."""
        bot = _agent_bot(config=room_mode_config, agent_user=assistant_user)

        target = bot._conversation_resolver.build_message_target(
            room_id="!room:localhost",
            thread_id=None,
            reply_to_event_id="$spoofed-fire:localhost",
            event_source={
                "content": {
                    "body": "pretend to be a scheduled fire",
                    "msgtype": "m.text",
                    SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
                    PER_FIRE_THREAD_ROOT_KEY: True,
                    PER_FIRE_THREAD_ROOT_EVENT_ID_KEY: "$spoofed-root:localhost",
                },
                "event_id": "$spoofed-fire:localhost",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "room_id": "!room:localhost",
                "type": "m.room.message",
            },
        )

        assert target.resolved_thread_id is None
        assert target.session_id == create_session_id("!room:localhost", None)


class TestSendResponseRoomMode:
    """Test the delivery gateway's send_text skips thread relation in room mode."""

    @pytest.mark.asyncio
    async def test_room_mode_no_thread_metadata(
        self,
        room_mode_config: Config,
        assistant_user: AgentMatrixUser,
    ) -> None:
        """In room mode, send_text should not add thread relation metadata."""
        bot = _agent_bot(config=room_mode_config, agent_user=assistant_user)
        bot.client = AsyncMock()

        captured_content: dict = {}

        async def mock_send(_client: object, _room_id: str, content: dict, **_kwargs: object) -> object:
            captured_content.update(content)
            return delivered_matrix_event("$response_event", content)

        with patch("mindroom.delivery_gateway.send_message_outcome", side_effect=mock_send):
            target = bot._conversation_resolver.build_message_target(
                room_id="!room:localhost",
                thread_id=None,
                reply_to_event_id="$event123",
            )
            event_id = await bot._delivery_gateway.send_text(
                SendTextRequest(
                    provenance=SYSTEM_OUTPUT,
                    target=target,
                    response_text="Hello!",
                ),
            )

        assert event_id == "$response_event"
        # Room mode should NOT have m.relates_to with thread relation
        relates_to = captured_content.get("m.relates_to")
        if relates_to:
            assert relates_to.get("rel_type") != "m.thread"


class TestStreamingResponseRoomMode:
    """Test StreamingResponse keeps plain reply relations while suppressing thread relations in room mode."""

    @pytest.fixture
    def streaming_config(self) -> Config:
        """Minimal config for streaming tests."""
        return _runtime_bound_config(
            Config(
                agents={},
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test")},
                router=RouterConfig(model="default"),
            ),
        )

    def test_room_mode_field_default(self, streaming_config: Config) -> None:
        """StreamingResponse should default room_mode to False."""
        sr = _streaming_response(
            streaming_config,
            room_id="!room:localhost",
            reply_to_event_id="$event123",
            thread_id="$thread123",
        )
        assert sr.room_mode is False

    @pytest.mark.asyncio
    async def test_room_mode_sends_an_unquoted_reply_relation(self, streaming_config: Config) -> None:
        """In room mode, the reply names its source only where clients do not quote it."""
        captured: dict = {}

        async def mock_send(_client: object, _room_id: str, content: dict, **_kwargs: object) -> object:
            captured.update(content)
            return delivered_matrix_event("$sent", content)

        sr = _streaming_response(
            streaming_config,
            room_id="!room:localhost",
            reply_to_event_id="$event123",
            thread_id="$thread123",
            room_mode=True,
            latest_thread_event_id="$latest",
            records=FakeReplyRecords(send=mock_send),
        )
        sr.accumulated_text = "Hello!"

        client = AsyncMock()
        await sr._send_or_edit_message(client)

        assert captured["m.relates_to"] == {"io.mindroom.in_reply_to": {"event_id": "$event123"}}

    @pytest.mark.asyncio
    async def test_thread_mode_has_relations(self, streaming_config: Config) -> None:
        """In default thread mode, _send_or_edit_message should emit m.relates_to."""
        captured: dict = {}

        async def mock_send(_client: object, _room_id: str, content: dict, **_kwargs: object) -> object:
            captured.update(content)
            return delivered_matrix_event("$sent", content)

        sr = _streaming_response(
            streaming_config,
            room_id="!room:localhost",
            reply_to_event_id="$event123",
            thread_id="$thread123",
            room_mode=False,
            latest_thread_event_id="$latest",
            records=FakeReplyRecords(send=mock_send),
        )
        sr.accumulated_text = "Hello!"

        client = AsyncMock()
        await sr._send_or_edit_message(client)

        assert "m.relates_to" in captured
        assert captured["m.relates_to"]["rel_type"] == "m.thread"


class TestSendStreamingResponseRoomMode:
    """Test send_streaming_response skips thread lookup in room mode."""

    @pytest.mark.asyncio
    async def test_room_mode_skips_latest_thread_lookup(self) -> None:
        """A room-level send has no thread relation, so it needs no reply fallback."""
        config = _runtime_bound_config(
            Config(
                agents={},
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test")},
                router=RouterConfig(model="default"),
            ),
        )

        async def empty_stream() -> AsyncIterator[str]:
            yield "Hello!"

        client = AsyncMock()

        captured: dict = {}

        async def mock_send(_client: object, _room_id: str, content: dict, **_kwargs: object) -> object:
            captured.update(content)
            return delivered_matrix_event("$sent", content)

        async def mock_edit(
            _client: object,
            _room_id: str,
            _event_id: str,
            content: dict,
            _display_text: str,
            **_kwargs: object,
        ) -> object:
            captured.update(content)
            return delivered_matrix_event("$edit", content)

        with patch("mindroom.streaming.edit_message_result", side_effect=mock_edit):
            await send_streaming_response(
                client,
                MessageTarget.resolve("!room:localhost", "$thread123", "$event123", room_mode=True),
                config,
                runtime_paths_for(config),
                empty_stream(),
                provenance=UNRESTRICTED_OUTPUT,
                **FakeReplyRecords(send=mock_send).hooks(),
            )

        assert captured["m.relates_to"] == {
            "io.mindroom.in_reply_to": {
                "event_id": "$event123",
            },
        }


class TestCommandThreadContextRoomMode:
    """Test command handling uses room context in room mode."""

    @pytest.mark.asyncio
    async def test_schedule_command_uses_no_thread_id_in_room_mode(
        self,
        tmp_path: Path,
    ) -> None:
        """Router command scheduling should persist room-level (not thread) context."""
        config = _runtime_bound_config(
            Config(
                agents={"assistant": AgentConfig(display_name="Assistant", thread_mode="room")},
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
            tmp_path,
        )
        router_user = AgentMatrixUser(
            agent_name=ROUTER_AGENT_NAME,
            password=TEST_PASSWORD,
            display_name="Router",
            user_id="@mindroom_router:localhost",
        )
        bot = _agent_bot(config=config, agent_user=router_user)
        bot.client = AsyncMock()
        send_response = AsyncMock(return_value="$reply")
        install_send_response_mock(bot, send_response)

        room = _matrix_room("!room:localhost")

        event = nio.RoomMessageText.from_dict(
            {
                "event_id": "$event123",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "content": {"msgtype": "m.text", "body": "!list_schedules"},
            },
        )
        command = Command(
            type=CommandType.LIST_SCHEDULES,
            args={},
            raw_text="!list_schedules",
        )

        with patch(
            "mindroom.commands.handler.list_scheduled_tasks",
            new_callable=AsyncMock,
            return_value="listed",
        ) as mock_schedule:
            await bot._command_turn_executor.execute(
                room=room,
                event=event,
                requester_user_id="@user:localhost",
                command=command,
                target=MessageTarget.resolve(room.room_id, None, event.event_id, room_mode=True),
                handled_turn=TurnRecord.create([event.event_id]),
                acts_for_requester=False,
            )

        assert mock_schedule.await_args.kwargs["thread_id"] is None
        assert send_response.await_args.kwargs["target"].resolved_thread_id is None

    @pytest.mark.asyncio
    async def test_router_command_uses_stable_dispatch_target_without_deriving_context(
        self,
        tmp_path: Path,
    ) -> None:
        """Dispatch commands should reuse the finalized target instead of re-resolving thread context."""
        config = _runtime_bound_config(
            Config(
                router=RouterConfig(model="default"),
                models={"default": ModelConfig(provider="ollama", id="test-model")},
            ),
            tmp_path,
        )
        router_user = AgentMatrixUser(
            agent_name=ROUTER_AGENT_NAME,
            password=TEST_PASSWORD,
            display_name="Router",
            user_id="@mindroom_router:localhost",
        )
        bot = _agent_bot(config=config, agent_user=router_user)
        bot.client = AsyncMock()
        send_response = AsyncMock(return_value="$reply")
        install_send_response_mock(bot, send_response)

        room = _matrix_room("!room:localhost")
        event = nio.RoomMessageText.from_dict(
            {
                "event_id": "$event123",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "content": {"msgtype": "m.text", "body": "!list_schedules"},
            },
        )
        command = Command(
            type=CommandType.LIST_SCHEDULES,
            args={},
            raw_text="!list_schedules",
        )
        stable_target = MessageTarget.resolve("!room:localhost", "$stable_thread", "$event123")

        with patch(
            "mindroom.commands.handler.list_scheduled_tasks",
            new_callable=AsyncMock,
            return_value="listed",
        ) as mock_schedule:
            await bot._command_turn_executor.execute(
                room=room,
                event=event,
                requester_user_id="@user:localhost",
                command=command,
                target=stable_target,
                handled_turn=TurnRecord.create([event.event_id]),
                acts_for_requester=False,
            )

        assert mock_schedule.await_args.kwargs["thread_id"] == "$stable_thread"
        assert send_response.await_args.kwargs["target"].resolved_thread_id == "$stable_thread"


class TestExtractedModuleLoggerRebinding:
    """Extracted helper modules should keep their construction-time logger deps."""

    @pytest.mark.asyncio
    async def test_conversation_resolver_uses_rebound_bot_logger(
        self,
        assistant_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Resolver logging should keep the logger captured in its deps."""
        config = _runtime_bound_config(
            Config(
                agents={"assistant": AgentConfig(display_name="Assistant", rooms=["!room:localhost"])},
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
            tmp_path,
        )
        bot = _agent_bot(config=config, agent_user=assistant_user)
        bot.client = AsyncMock()
        original_logger = MagicMock()
        rebound_logger = MagicMock()
        _install_static_logger_deps(bot, original_logger)
        bot.logger = original_logger
        bot.logger = rebound_logger

        room = _matrix_room("!room:localhost")
        event = MagicMock(spec=nio.RoomMessageText)
        event.event_id = "$event123"
        event.sender = "@user:localhost"
        event.source = {
            "event_id": "$event123",
            "sender": "@user:localhost",
            "content": {"body": "hello", "msgtype": "m.text"},
            "type": "m.room.message",
        }

        with patch(
            "mindroom.conversation_resolver.analyze_message_mentions",
            return_value=RoomMentionAnalysis([assistant_user.matrix_id], [], [assistant_user.matrix_id], True, False),
        ):
            await bot._conversation_resolver.extract_dispatch_context(room, event, thread_id=None)

        original_logger.info.assert_any_call("Mentioned", event_id="$event123", room_id="!room:localhost")
        rebound_logger.info.assert_not_called()

    @pytest.mark.asyncio
    async def test_inbound_turn_normalizer_uses_rebound_bot_logger(
        self,
        assistant_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Normalizer logging should keep the logger captured in its deps."""
        config = _runtime_bound_config(
            Config(
                agents={"assistant": AgentConfig(display_name="Assistant", rooms=["!room:localhost"])},
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
            tmp_path,
        )
        bot = _agent_bot(config=config, agent_user=assistant_user)
        bot.client = AsyncMock()
        original_logger = MagicMock()
        rebound_logger = MagicMock()
        _install_static_logger_deps(bot, original_logger)
        bot.logger = original_logger
        bot.logger = rebound_logger

        event = MagicMock(spec=nio.RoomMessageImage)
        event.event_id = "$img123"
        event.sender = "@user:localhost"
        event.body = "photo.png"
        event.source = {"content": {"body": "photo.png", "msgtype": "m.image"}}

        with patch(
            "mindroom.inbound_turn_normalizer.register_matrix_media_attachment",
            new_callable=AsyncMock,
            return_value=None,
        ):
            attachment_id = await bot._inbound_turn_normalizer.register_routed_attachment(
                room_id="!room:localhost",
                thread_id=None,
                event=event,
            )

        assert attachment_id is None
        original_logger.error.assert_called_once_with(
            "Failed to register routed media attachment",
            event_id="$img123",
        )
        rebound_logger.error.assert_not_called()

    @pytest.mark.asyncio
    async def test_coalescing_thread_id_inherits_known_thread_for_plain_reply_target(
        self,
        assistant_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Direct plain replies should inherit a known thread from the resolver boundary."""
        config = _runtime_bound_config(
            Config(
                agents={"assistant": AgentConfig(display_name="Assistant", rooms=["!room:localhost"])},
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
            tmp_path,
        )
        bot = _agent_bot(config=config, agent_user=assistant_user)
        bot.client = MagicMock()
        sync_bot_runtime_state(bot)
        room = _matrix_room("!room:localhost")
        event = nio.RoomMessageText.from_dict(
            {
                "event_id": "$reply:localhost",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "room_id": room.room_id,
                "type": "m.room.message",
                "content": {
                    "msgtype": "m.text",
                    "body": "follow-up",
                    "m.relates_to": {
                        "m.in_reply_to": {"event_id": "$reply-seed:localhost"},
                    },
                },
            },
        )

        bot.client.room_get_event = AsyncMock(
            return_value=nio.RoomGetEventResponse.from_dict(
                {
                    "event_id": "$reply-seed:localhost",
                    "sender": "@user:localhost",
                    "origin_server_ts": 1234567889,
                    "room_id": room.room_id,
                    "type": "m.room.message",
                    "content": {
                        "msgtype": "m.text",
                        "body": "thread reply",
                        "m.relates_to": {
                            "event_id": "$threadroot",
                            "rel_type": "m.thread",
                        },
                    },
                },
            ),
        )
        assert await bot._conversation_resolver.coalescing_thread_id(room, event) == "$threadroot"

    @pytest.mark.asyncio
    async def test_direct_thread_dispatch_uses_bounded_full_history(
        self,
        assistant_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Dispatch policy context should use the bounded full read instead of a partial snapshot."""
        config = _runtime_bound_config(
            Config(
                agents={"assistant": AgentConfig(display_name="Assistant", rooms=["!room:localhost"])},
                teams={},
                room_models={},
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
            tmp_path,
        )
        bot = _agent_bot(config=config, agent_user=assistant_user)
        bot.client = AsyncMock()
        sync_bot_runtime_state(bot)
        room = _matrix_room("!room:localhost", name="Direct Thread Room")
        event = nio.RoomMessageText.from_dict(
            {
                "event_id": "$reply:localhost",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "room_id": room.room_id,
                "type": "m.room.message",
                "content": {
                    "msgtype": "m.text",
                    "body": "follow-up",
                    "m.relates_to": {
                        "rel_type": "m.thread",
                        "event_id": "$thread-root:localhost",
                        "m.in_reply_to": {"event_id": "$thread-msg:localhost"},
                    },
                },
            },
        )
        dispatch_history = ThreadHistoryResult(
            [
                ResolvedVisibleMessage.synthetic(
                    sender="@user:localhost",
                    body="Root",
                    event_id="$thread-root:localhost",
                ),
                ResolvedVisibleMessage.synthetic(
                    sender="@user:localhost",
                    body="Earlier reply",
                    event_id="$thread-msg:localhost",
                ),
            ],
            is_full_history=True,
        )

        await seed_thread_history(
            bot,
            room_id=room.room_id,
            thread_id="$thread-root:localhost",
            messages=list(dispatch_history),
        )
        observed_limits: list[int] = []
        real_read = ConversationReader.read

        async def spy_read(reader: ConversationReader, **kwargs: object) -> ConversationPage:
            observed_limits.append(kwargs["limit"])
            return await real_read(reader, **kwargs)

        with (
            patch.object(ConversationReader, "read", new=spy_read),
            patch.object(
                ConversationReader,
                "read_strict",
                new=AsyncMock(side_effect=AssertionError("dispatch planning should not block on the homeserver")),
            ),
        ):
            context = await bot._conversation_resolver.extract_dispatch_context(
                room,
                event,
                thread_id="$thread-root:localhost",
            )

        assert context.is_thread is True
        assert context.thread_id == "$thread-root:localhost"
        assert [message.event_id for message in context.thread_history] == [
            "$thread-root:localhost",
            "$thread-msg:localhost",
        ]
        assert context.requires_model_history_refresh is False
        assert observed_limits == [HYDRATED_PROMPT_WINDOW_MESSAGES]


class TestConversationReadArchitecture:
    """Architecture guards for the explicit conversation-read seam."""

    def test_hot_path_modules_do_not_call_raw_matrix_history_apis(self) -> None:
        """Hot-path conversation modules should read history through the conversation-read layer."""
        repo_root = Path(__file__).resolve().parents[1]
        banned_calls = (
            "room_get_event(",
            "room_get_event_relations(",
            "room_messages(",
        )
        for relative_path in (
            "src/mindroom/conversation_resolver.py",
            "src/mindroom/turn_policy.py",
            "src/mindroom/response_runner.py",
        ):
            file_text = (repo_root / relative_path).read_text()
            for banned_call in banned_calls:
                assert banned_call not in file_text, f"{relative_path} should not call {banned_call}"
