"""Router-specific dispatch behavior: welcomes, media routing, and dispatch parity."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import nio
import pytest
from structlog.testing import capture_logs

from mindroom.attachments.storage import _attachment_id_for_event, register_local_attachment
from mindroom.authorization import ResponderCandidatePermissions
from mindroom.bot_runtime_view import BotRuntimeState
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, RouterConfig
from mindroom.constants import ATTACHMENT_IDS_KEY, FORK_CONTENT_KEY, ORIGINAL_SENDER_KEY, SOURCE_KIND_KEY
from mindroom.conversation_resolver import MessageContext
from mindroom.dispatch_handoff import PreparedIngress, prepare_media_ingress
from mindroom.dispatch_source import SCHEDULED_SOURCE_KIND
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.judgment.observation import bind_judgment_observer
from mindroom.llm.errors import ModelSafeguardRefusal
from mindroom.matrix.thread_history_result import ThreadHistoryResult
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix_content_keys import ROUTE_EVENT_TYPE, SCHEDULED_HISTORY_LIMIT_KEY
from mindroom.message_target import MessageTarget
from mindroom.mid_turn import MidTurnMode
from mindroom.orchestration.config_updates import build_config_update_plan
from mindroom.providers import registry
from mindroom.providers.pipeline import compose
from mindroom.providers.pipeline.remote_media import remote_media_stream
from mindroom.response_runner import ResponseRunner
from mindroom.router.relay import execute_router_relay
from mindroom.routing_judgment import ResponderSelection
from mindroom.teams.formation import TeamResolution
from mindroom.thread_utils import AgentResponseDecision
from mindroom.turn_policy import TurnPolicy
from mindroom.turn_record import SourceDisposition, TurnRecord
from mindroom.turn_restrictions import TurnRestrictions
from mindroom.turns.dispatch import TurnDispatcher, _PreparedTextDispatch
from tests.access_schema_support import with_current_room_member_access
from tests.bot_helpers import (
    AgentBotTestBase,
    _attachment_record_stub,
    _matrix_room,
    _room_send_response,
    _runtime_bound_config,
    _wrap_extracted_collaborators,
    make_mock_agent_user,
    make_test_agent_bot,
    unique_room_send_responses,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer
from tests.identity_helpers import entity_ids
from tests.journal_helpers import admit_dispatch_event
from tests.matrix_state_helpers import make_room_get_state_mock, room_state_from_room
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import make_matrix_client_mock, runtime_paths_for
from tests.support.common import TEST_PASSWORD
from tests.support.delivery import parsed_route
from tests.support.turn_deps import install_runtime_journal_support
from tests.support.turn_inputs import drain_coalescing
from tests.support.turn_mocks import install_generate_response_mock, install_send_response_mock, make_visible_message
from tests.threading_helpers import seed_thread_history
from tests.turn_dispatch_helpers import make_test_turn

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from mindroom.attachments.storage import AttachmentRecord
    from mindroom.config.ai_policy import AIPurpose
    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage


def _owner_user() -> AgentMatrixUser:
    """Create the owner account used by the router dispatch tests."""
    return AgentMatrixUser(
        agent_name="router",
        user_id="@mindroom_router:localhost",
        display_name="Router Agent",
        password=TEST_PASSWORD,
        access_token="mock_test_token",  # noqa: S106
    )


def _config(tmp_path: Path, *names: str) -> Config:
    """Bind a test config with the named agents in the same room."""
    return _runtime_bound_config(
        with_current_room_member_access(
            Config(
                agents={
                    name: AgentConfig(display_name=f"{name.title()}Agent", rooms=["!test:localhost"]) for name in names
                },
                authorization={},
            ),
        ),
        tmp_path,
    )


def _candidates(config: Config, *names: str) -> ResponderCandidatePermissions:
    """Allow the named candidates to respond, in the order given."""
    ids = entity_ids(config, runtime_paths_for(config))
    return ResponderCandidatePermissions([ids[name] for name in names], [])


def _registered_pdf(tmp_path: Path, room_id: str, event_id: str) -> AttachmentRecord:
    """Register a local PDF for a file event without a thread scope."""
    media_path = tmp_path / "incoming_media" / f"{event_id.removeprefix('$')}.pdf"
    media_path.parent.mkdir(parents=True, exist_ok=True)
    media_path.write_bytes(b"%PDF")
    record = register_local_attachment(
        tmp_path,
        media_path,
        kind="file",
        attachment_id=_attachment_id_for_event(event_id),
        filename="report.pdf",
        mime_type="application/pdf",
        room_id=room_id,
        thread_id=None,
        source_event_id=event_id,
        sender="@user:localhost",
    )
    assert record is not None
    return record


@pytest.fixture
def mock_agent_user() -> AgentMatrixUser:
    """Mock agent user for testing."""
    return make_mock_agent_user()


def _router_room(router_id: str) -> nio.MatrixRoom:
    return _matrix_room(
        "!test:localhost",
        router_id,
        user_ids=(router_id, "@mindroom_calculator:localhost", "@mindroom_general:localhost", "@user:localhost"),
    )


async def _assert_fork_handoff_reply(
    config: Config,
    route: nio.UnknownEvent,
    local_history: Sequence[ResolvedVisibleMessage],
    *,
    fixed: bool,
) -> None:
    """Deliver the steward's actual route through the responder's journal, dispatch and locked turn."""
    paths = runtime_paths_for(config)
    agent = entity_ids(config, paths)["general"].full_id
    user = AgentMatrixUser(agent_name="general", user_id=agent, display_name="General", password=TEST_PASSWORD)
    bot = make_test_agent_bot(user, config=config, runtime_paths=paths)
    client = make_matrix_client_mock(user_id=agent)
    bot.client = client
    unique_room_send_responses(client)
    sender = "@user:localhost"
    room = _matrix_room("!test:localhost", agent, user_ids=(agent, sender, route.sender))
    parent_room = _matrix_room("!source:localhost", agent, user_ids=(agent, sender, route.sender))
    client.rooms = {r.room_id: r for r in (room, parent_room)}
    await seed_thread_history(bot, room_id=room.room_id, thread_id="$fork", messages=local_history)
    await seed_thread_history(
        bot,
        room_id=parent_room.room_id,
        thread_id="$parent",
        messages=[make_visible_message(sender=sender, body="cross-room parent", event_id="$parent")],
    )

    placeholder_seen: list[bool] = []

    def read_state(room_id: str) -> nio.RoomGetStateResponse:
        placeholder_seen.append(
            any(call.kwargs["content"].get("body") == "Thinking..." for call in client.room_send.await_args_list),
        )
        return room_state_from_room(client.rooms[room_id])

    client.room_get_state = AsyncMock(side_effect=read_state)
    with patch.object(ResponseRunner, "_generate_and_settle", new_callable=AsyncMock) as generate:
        await admit_dispatch_event(bot._journal_dispatcher, room, route, EventKind.ROUTE, EventClass.ACTIONABLE)
        await bot._journal_dispatcher.drain_once()
        await drain_coalescing(bot)

    if fixed:
        client.room_get_state.assert_not_awaited()
        generate.assert_not_awaited()
        assert [call.kwargs["content"].get("body") for call in client.room_send.await_args_list] == [
            "Usage: /goal <task>.",
        ]
    else:
        assert placeholder_seen == [True, True]
        generate.assert_awaited_once()
        history = generate.await_args.args[0].request.thread_history
        assert [(message.room_id, message.event_id) for message in history] == [
            (parent_room.room_id, "$parent"),
            *((None, message.event_id) for message in local_history),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["judge", "suggest", "single", "thread-candidate", "fixed"])
async def test_router_refreshes_deferred_fork_only_for_ai_selection(tmp_path: Path, mode: str) -> None:
    """AI routing sees authorized history; a deterministic handoff needs no authorization before its reply."""
    config = _config(tmp_path, "general", "calculator", "research")
    paths = runtime_paths_for(config)
    ids = entity_ids(config, paths)
    owner = _owner_user()
    bot = make_test_agent_bot(owner, config=config, runtime_paths=paths)
    client = make_matrix_client_mock(user_id=owner.user_id)
    bot.client = client
    sender = "@user:localhost"
    room = _matrix_room(
        "!test:localhost",
        owner.user_id,
        user_ids=(owner.user_id, sender, *(i.full_id for i in ids.values())),
    )
    source = _matrix_room("!source:localhost", owner.user_id, user_ids=(owner.user_id, sender))
    client.rooms = {r.room_id: r for r in (room, source)}
    client.room_get_state = make_room_get_state_mock(client)
    client.room_send.return_value = _room_send_response("$route")
    await seed_thread_history(
        bot,
        room_id=source.room_id,
        thread_id="$parent",
        messages=[make_visible_message(sender=sender, body="cross-room parent", event_id="$parent")],
    )
    local_history = [
        make_visible_message(
            sender=sender,
            event_id="$fork",
            body="fork",
            content={
                FORK_CONTENT_KEY: {"room_id": source.room_id, "thread_id": "$parent", "event_id": "$parent"},
            },
        ),
    ]
    if mode in {"judge", "thread-candidate"}:
        local_history.extend(
            make_visible_message(sender=ids[name].full_id, body="earlier answer") for name in ("general", "calculator")
        )
    body = "/goal" if mode == "fixed" else "go on"
    local_history.append(make_visible_message(sender=sender, event_id="$current", body=body))
    await seed_thread_history(bot, room_id=room.room_id, thread_id="$fork", messages=local_history)
    event = PreparedIngress(sender, "$current", body, {"content": {"msgtype": "m.text", "body": body}})
    deps = bot._turn_dispatcher.deps
    context = await deps.resolver.extract_dispatch_context(room, event, thread_id="$fork", requester_id=sender)
    assert context.requires_model_history_refresh
    client.room_get_state.assert_not_awaited()
    candidates = [ids["general"]]
    if mode != "single":
        candidates.append(ids["calculator" if mode == "judge" else "research"])
    turn = TurnRecord.create(
        [event.event_id],
        source_event_prompts={event.event_id: event.body},
        source_dispositions={event.event_id: SourceDisposition.GOAL_USAGE} if mode == "fixed" else None,
    )

    with (
        patch.object(TurnPolicy, "responder_candidates_for_room", AsyncMock(return_value=candidates)),
        patch(
            "mindroom.router.relay.judge_thread_responder",
            AsyncMock(return_value=ResponderSelection("general")),
        ) as judge,
        patch(
            "mindroom.router.relay.suggest_responder_for_message",
            AsyncMock(return_value=ResponderSelection("general")),
        ) as suggest,
    ):
        await execute_router_relay(
            deps,
            room,
            event,
            context.thread_history,
            thread_id="$fork",
            requester_user_id=sender,
            restrictions=TurnRestrictions(),
            requires_model_history_refresh=context.requires_model_history_refresh,
            handled_turn=turn,
        )

    assert judge.await_count == (mode == "judge")
    assert suggest.await_count == (mode == "suggest")
    if mode in {"judge", "suggest"}:
        assert [call.args[0] for call in client.room_get_state.await_args_list] == [source.room_id, room.room_id]
        ai_history = judge.await_args.args[5] if mode == "judge" else suggest.await_args.args[4]
        assert [message.event_id for message in ai_history] == ["$parent", *(m.event_id for m in local_history[:-1])]
    else:
        client.room_get_state.assert_not_awaited()
    if mode in {"single", "fixed"}:
        [sent] = client.room_send.await_args_list
        route = parsed_route(sent.kwargs["content"], sender=owner.user_id)
        await _assert_fork_handoff_reply(config, route, local_history, fixed=mode == "fixed")


@pytest.mark.asyncio
@pytest.mark.parametrize("purpose", ["routing", "judgment"])
@pytest.mark.parametrize(
    ("phase", "revoked"),
    [
        ("refresh", "personal"),
        ("refresh", "operator"),
        ("dispatch", "personal"),
        ("dispatch", "operator"),
        ("fallback", "personal"),
        ("fallback", "operator"),
        ("failure", "operator"),
    ],
)
async def test_router_does_not_dispatch_after_ai_policy_publication(
    tmp_path: Path,
    purpose: AIPurpose,
    revoked: str,
    phase: str,
) -> None:
    """A policy-only reload can revoke either route after history refresh starts or after provider entry."""
    config = _config(tmp_path, "general", "calculator")
    config.router = RouterConfig(model="operator", judgment="disabled")
    failover = phase in {"failure", "fallback"}
    config.models["operator"] = ModelConfig(
        provider="openai",
        id="operator",
        tags=["operator"],
        fallbacks=["backup"] if failover else [],
    )
    config.models["backup"] = ModelConfig(provider="openai", id="backup", tags=["backup"])
    config.models["personal"] = ModelConfig(
        provider="codex",
        id="personal",
        tags=["personal"],
        extra_kwargs={"auth_scope": "user"},
    )
    config.room_models["!test:localhost"] = "personal"
    tags = ["personal", "operator", "backup"]
    config.ai_policy = AIPolicyConfig(default=[], purposes={purpose: tags})
    runtime = ready_runtime(config, runtime_paths_for(config))
    owner = _owner_user()
    bot = make_test_agent_bot(owner, orchestrator=runtime)
    client = make_matrix_client_mock(user_id=owner.user_id)
    bot.client = client
    room = _router_room(owner.user_id)
    client.rooms = {room.room_id: room}
    client.room_send.return_value = _room_send_response("$route")
    ids = entity_ids(config, runtime.runtime_paths)
    for name in config.agents:
        user = replace(make_mock_agent_user(), agent_name=name, user_id=ids[name].full_id)
        make_test_agent_bot(user, orchestrator=runtime)
    history = [
        make_visible_message(sender="@user:localhost", body="context", event_id="$fork"),
        *(
            make_visible_message(sender=ids[name].full_id, body="answer")
            for name in ("general", "calculator")
            if purpose == "judgment"
        ),
    ]
    event = PreparedIngress("@user:localhost", "$current", "go on", {"content": {"msgtype": "m.text", "body": "go on"}})
    policy = AIPolicyConfig(default=[], purposes={purpose: [tag for tag in tags if tag != revoked]})
    plan = build_config_update_plan(
        current_config=config,
        new_config=config.model_copy(update={"ai_policy": policy}),
        bots=runtime.agent_bots,
    )
    assert not plan.requires_response_drain

    def publish_at(stage: str) -> None:
        if phase == stage:
            runtime._publish_config(plan, staged=None)

    async def refresh(*_args: object, **_kwargs: object) -> list[ResolvedVisibleMessage]:
        publish_at("refresh")
        return history

    def dispatch(inner: ModelProvider, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        publish_at("fallback" if request.fallback_model else "dispatch")
        return remote_media_stream(inner, request)

    async def refuse() -> None:
        publish_at("failure")
        raise ModelSafeguardRefusal(provider="Synthetic")

    output = '{"choice":"candidate_0"}' if purpose == "judgment" else '{"entity_name":"general","reasoning":"fit"}'
    model = ScriptedModel([[Await(refuse)], answer(output)] if failover else [answer(output)])
    summaries = []
    with (
        patch.object(
            TurnPolicy,
            "responder_candidates_for_room",
            AsyncMock(return_value=[ids["general"], ids["calculator"]]),
        ),
        patch.object(bot._turn_dispatcher.deps.resolver, "fetch_thread_history", side_effect=refresh),
        patch.object(registry, "_build_adapter", return_value=model),
        patch.object(compose, "remote_media_stream", dispatch),
        bind_judgment_observer(summaries.append),
        capture_logs() as logs,
    ):
        await execute_router_relay(
            bot._turn_dispatcher.deps,
            room,
            event,
            history,
            thread_id="$fork",
            requester_user_id=event.sender,
            restrictions=TurnRestrictions(),
            requires_model_history_refresh=True,
            handled_turn=TurnRecord.create([event.event_id], source_event_prompts={event.event_id: event.body}),
        )

    assert runtime.config is plan.new_config
    assert [req.fallback_model for req in model.requests] == ([None] if failover else [])
    [sent] = client.room_send.await_args_list
    assert sent.kwargs["content"][ROUTE_EVENT_TYPE]["entity"] == ids["calculator"].full_id
    assert any(
        log.get("event") == "ai_policy_blocked" and log.get("destination") == f"models.{revoked}" for log in logs
    )
    assert all(log.get("event") != "model_fallback_used" for log in logs)
    if purpose == "judgment":
        [summary] = summaries
        assert summary.failure == "policy_blocked"


class TestAgentBot(AgentBotTestBase):
    """Bot behavior tests moved verbatim from tests/test_multi_agent_bot.py."""

    @pytest.mark.asyncio
    async def test_router_routes_image_messages_in_multi_agent_rooms(
        self,
        tmp_path: Path,
    ) -> None:
        """Router should call _handle_ai_routing for images in multi-responder rooms."""
        agent_user = _owner_user()

        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(agent_user, config=config, runtime_paths=runtime_paths_for(config))
        _wrap_extracted_collaborators(bot)
        bot.client = AsyncMock()
        bot.logger = MagicMock()

        room = nio.MatrixRoom(room_id="!test:localhost", own_user_id="@mindroom_router:localhost")
        room.users = {
            "@mindroom_router:localhost": nio.MatrixUser("@mindroom_router:localhost"),
            "@mindroom_general:localhost": nio.MatrixUser("@mindroom_general:localhost"),
            "@mindroom_calculator:localhost": nio.MatrixUser("@mindroom_calculator:localhost"),
            "@user:localhost": nio.MatrixUser("@user:localhost"),
        }

        event = nio.RoomMessageImage.from_dict(
            {
                "event_id": "$img_route",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "content": {
                    "msgtype": "m.image",
                    "body": "photo.jpg",
                    "url": "mxc://localhost/test_image",
                    "info": {"mimetype": "image/jpeg"},
                },
            },
        )

        with (
            patch(
                "mindroom.turns.dispatch.execute_router_relay",
                new_callable=AsyncMock,
                return_value=None,
            ) as mock_relay,
            patch("mindroom.turn_policy.get_agents_in_thread", return_value=[]),
            patch("mindroom.turn_policy.thread_requires_explicit_agent_targeting", return_value=False),
            patch("mindroom.turn_policy.classify_responder_candidates_from_cached_room") as mock_get_available,
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
            patch("mindroom.dispatch_handoff.extract_media_caption", return_value="[Attached image]"),
        ):
            mock_get_available.return_value = _candidates(config, "general", "calculator")
            await bot._on_media_message(room, event)
            await drain_coalescing(bot)

        mock_relay.assert_called_once_with(
            bot._turn_dispatcher.deps,
            room,
            event,
            (),
            "$img_route",
            message="[Attached image]",
            requester_user_id="@user:localhost",
            command_event_ids=frozenset(),
            requires_model_history_refresh=False,
            extra_content={"com.mindroom.original_sender": "@user:localhost"},
            media_events=[event],
            handled_turn=ANY,
            prompt_is_structured=False,
            mid_turn_mode=MidTurnMode.AUTO,
            restrictions=TurnRestrictions(),
        )

    @pytest.mark.asyncio
    async def test_a_turn_whose_one_source_is_its_routed_media_passes_its_record(
        self,
        tmp_path: Path,
    ) -> None:
        """A one-source turn routed as its media event still carries its prepared source record."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(make_mock_agent_user(), config=config, runtime_paths=runtime_paths_for(config))
        room = nio.MatrixRoom(room_id="!test:localhost", own_user_id=bot.agent_user.user_id)
        image = nio.RoomMessageImage.from_dict(
            {
                "event_id": "$img",
                "sender": "@user:localhost",
                "origin_server_ts": 1,
                "content": {"msgtype": "m.image", "body": "photo.jpg", "url": "mxc://localhost/img"},
            },
        )
        text = PreparedIngress(
            sender="@user:localhost",
            event_id="$text",
            body="[Attached image]",
            source={"content": {"msgtype": "m.text", "body": "[Attached image]"}},
        )
        turn = make_test_turn(
            room,
            text,
            "@user:localhost",
            media_events=[image],
            handled_turn=TurnRecord.create(["$img"]),
        )
        prepared = _PreparedTextDispatch(
            turn=turn,
            handled_turn=turn.handled_turn,
            dispatch=MagicMock(),
            dispatch_started_at=0.0,
        )

        with patch("mindroom.turns.dispatch.execute_router_relay", new=AsyncMock(return_value=None)) as relay:
            await bot._turn_dispatcher._execute_route_plan(prepared, None)

        assert relay.await_args.args[2] is image
        assert relay.await_args.kwargs["handled_turn"] == turn.handled_turn

    @pytest.mark.asyncio
    async def test_a_turn_that_is_no_route_needs_no_content_to_pass_the_route_reader(self, tmp_path: Path) -> None:
        """Only a route's content is read for its prompt: a synthetic event without content passes as it is."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(make_mock_agent_user(), config=config, runtime_paths=runtime_paths_for(config))
        room = nio.MatrixRoom(room_id="!test:localhost", own_user_id=bot.agent_user.user_id)
        text = PreparedIngress(
            sender="@user:localhost",
            event_id="$text",
            body="hello",
            source={"content": {"msgtype": "m.text", "body": "hello"}},
        )
        turn = make_test_turn(room, text, "@user:localhost")
        turn = replace(turn, event=replace(turn.event, source={}))

        assert await bot._turn_dispatcher._with_routed_text(turn) is turn

    @pytest.mark.asyncio
    async def test_router_joined_room_startup_sends_welcome_after_join(
        self,
        tmp_path: Path,
    ) -> None:
        """Startup room joins should cache the room locally before sending a welcome."""
        agent_user = _owner_user()
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(agent_user, config=config, runtime_paths=runtime_paths_for(config))
        install_runtime_journal_support(bot)
        bot.rooms = ["!welcome:localhost"]
        bot.client = AsyncMock()
        bot.client.user_id = agent_user.user_id
        bot.client.rooms = {}
        bot.client.join = AsyncMock(return_value=nio.JoinResponse("!welcome:localhost"))
        bot.client.room_messages = AsyncMock(
            return_value=nio.RoomMessagesResponse(
                room_id="!welcome:localhost",
                chunk=[],
                start="",
                end=None,
            ),
        )

        async def fake_send_response(*, target: MessageTarget, **_: object) -> str:
            assert target.room_id in bot.client.rooms
            return "$welcome"

        send_response = AsyncMock(side_effect=fake_send_response)
        install_send_response_mock(bot, send_response)
        with (
            patch(
                "mindroom.bot_room_lifecycle.generate_welcome_message_for_room",
                new=MagicMock(return_value="Welcome"),
            ),
            patch("mindroom.bot_room_lifecycle.get_joined_rooms", new=AsyncMock(return_value=[])),
        ):
            await bot._room_lifecycle.join_configured_rooms()

        assert "!welcome:localhost" in bot.client.rooms
        bot.client.join.assert_awaited_once_with("!welcome:localhost")
        send_response.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_router_routes_file_messages_with_sender_metadata(
        self,
        tmp_path: Path,
    ) -> None:
        """Router should pass sender metadata when routing file messages."""
        agent_user = _owner_user()

        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(agent_user, config=config, runtime_paths=runtime_paths_for(config))
        _wrap_extracted_collaborators(bot)
        bot.client = AsyncMock()
        bot.logger = MagicMock()

        room = nio.MatrixRoom(room_id="!test:localhost", own_user_id="@mindroom_router:localhost")
        room.users = {
            "@mindroom_router:localhost": nio.MatrixUser("@mindroom_router:localhost"),
            "@mindroom_general:localhost": nio.MatrixUser("@mindroom_general:localhost"),
            "@mindroom_calculator:localhost": nio.MatrixUser("@mindroom_calculator:localhost"),
            "@user:localhost": nio.MatrixUser("@user:localhost"),
        }

        event = nio.RoomMessageFile.from_dict(
            {
                "event_id": "$file_route",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "content": {
                    "msgtype": "m.file",
                    "body": "report.pdf",
                    "url": "mxc://localhost/test_file",
                    "info": {"mimetype": "application/pdf"},
                },
            },
        )
        attachment_record = _registered_pdf(tmp_path, room.room_id, event.event_id)

        with (
            patch(
                "mindroom.turns.dispatch.execute_router_relay",
                new_callable=AsyncMock,
                return_value=None,
            ) as mock_relay,
            patch("mindroom.turn_policy.get_agents_in_thread", return_value=[]),
            patch("mindroom.turn_policy.thread_requires_explicit_agent_targeting", return_value=False),
            patch("mindroom.turn_policy.classify_responder_candidates_from_cached_room") as mock_get_available,
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
            patch(
                "mindroom.inbound_turn_normalizer.register_matrix_media_attachment",
                new_callable=AsyncMock,
                return_value=attachment_record,
            ) as mock_register_file,
        ):
            mock_get_available.return_value = _candidates(config, "general", "calculator")
            await bot._on_media_message(room, event)
            await drain_coalescing(bot)

        mock_relay.assert_called_once()
        mock_register_file.assert_not_awaited()
        call_kwargs = mock_relay.call_args.kwargs
        assert call_kwargs["message"] == "[Attached file]"
        assert call_kwargs["requester_user_id"] == "@user:localhost"
        assert call_kwargs["extra_content"] == {ORIGINAL_SENDER_KEY: "@user:localhost"}

    @pytest.mark.parametrize("caption_in_upload_thread", [True, False])
    @pytest.mark.asyncio
    async def test_router_leaves_an_upload_to_the_agent_its_caption_names(
        self,
        tmp_path: Path,
        caption_in_upload_thread: bool,
    ) -> None:
        """An upload whose caption names an agent must not also be routed elsewhere."""
        agent_user = _owner_user()

        config = self._config_for_storage(tmp_path)
        # A top-level caption joins its upload only when sent within the debounce window of it.
        config.defaults.coalescing.debounce_ms = 1000
        bot = make_test_agent_bot(agent_user, config=config, runtime_paths=runtime_paths_for(config))
        _wrap_extracted_collaborators(bot)
        bot.client = make_matrix_client_mock(user_id=agent_user.user_id)
        bot.logger = MagicMock()

        room = nio.MatrixRoom(room_id="!test:localhost", own_user_id="@mindroom_router:localhost")
        for user_id in (
            "@mindroom_router:localhost",
            "@mindroom_general:localhost",
            "@mindroom_calculator:localhost",
            "@user:localhost",
        ):
            room.add_member(user_id, None, None)
        room.members_synced = True

        upload = nio.RoomMessageFile.from_dict(
            {
                "event_id": "$upload",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "content": {
                    "msgtype": "m.file",
                    "body": "report.pdf",
                    "url": "mxc://localhost/test_file",
                    "info": {"mimetype": "application/pdf"},
                },
            },
        )
        caption_content: dict[str, object] = {
            "msgtype": "m.text",
            "body": "@mindroom_general:localhost review this",
            "m.mentions": {"user_ids": ["@mindroom_general:localhost"]},
        }
        if caption_in_upload_thread:
            caption_content["m.relates_to"] = {"rel_type": "m.thread", "event_id": "$upload"}
        caption = nio.RoomMessageText.from_dict(
            {
                "event_id": "$caption",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567891,
                "content": caption_content,
            },
        )
        root_response = nio.RoomGetEventResponse()
        root_response.event = upload
        bot.client.room_get_event.return_value = root_response
        plans: list[tuple[str, tuple[str, ...]]] = []

        async def record_plan(_dispatcher: object, prepared: object, plan: object, **_: object) -> None:
            plans.append((plan.kind, tuple(prepared.handled_turn.source_event_ids)))

        with (
            patch(
                "mindroom.turns.dispatch.execute_router_relay",
                new_callable=AsyncMock,
                return_value=None,
            ) as mock_relay,
            patch("mindroom.turn_policy.classify_responder_candidates_from_cached_room") as mock_get_available,
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
            patch.object(TurnDispatcher, "_apply_turn_plan", new=record_plan),
        ):
            mock_get_available.return_value = _candidates(config, "general", "calculator")
            await bot._on_media_message(room, upload)
            await bot._on_message(room, caption)
            await drain_coalescing(bot)

        assert plans == [("ignore", ("$upload", "$caption"))]
        mock_relay.assert_not_called()

    @pytest.mark.asyncio
    async def test_router_routing_registers_file_with_effective_thread_scope(
        self,
        tmp_path: Path,
    ) -> None:
        """Router should register routed file attachments using the outgoing thread scope."""
        agent_user = _owner_user()

        config = _runtime_bound_config(
            Config(
                agents={
                    "general": AgentConfig(
                        display_name="General",
                        rooms=["!test:localhost"],
                        thread_mode="room",
                    ),
                },
            ),
            tmp_path,
        )
        bot = make_test_agent_bot(agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = AsyncMock()
        send_response = AsyncMock(return_value="$route")
        install_send_response_mock(bot, send_response)

        room = nio.MatrixRoom(room_id="!test:localhost", own_user_id="@mindroom_router:localhost")
        event = nio.RoomMessageFile.from_dict(
            {
                "event_id": "$file_route",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "content": {
                    "msgtype": "m.file",
                    "body": "report.pdf",
                    "url": "mxc://localhost/test_file",
                    "info": {"mimetype": "application/pdf"},
                },
            },
        )
        attachment_record = _registered_pdf(tmp_path, room.room_id, event.event_id)

        with (
            patch(
                "mindroom.router.relay.suggest_responder_for_message",
                new_callable=AsyncMock,
                return_value=ResponderSelection("general"),
            ),
            patch(
                "mindroom.inbound_turn_normalizer.register_matrix_media_attachment",
                new_callable=AsyncMock,
                return_value=attachment_record,
            ) as mock_register_file,
        ):
            await execute_router_relay(
                bot._turn_dispatcher.deps,
                room=room,
                event=event,
                thread_history=[],
                thread_id=None,
                message="[Attached file]",
                requester_user_id="@user:localhost",
                restrictions=TurnRestrictions(),
                extra_content={ORIGINAL_SENDER_KEY: "@user:localhost"},
            )

        mock_register_file.assert_awaited_once()
        assert mock_register_file.await_args.kwargs["thread_id"] is None
        route = bot._delivery_gateway.send_route.await_args.args[1]
        assert route[ATTACHMENT_IDS_KEY] == [attachment_record.attachment_id]
        send_response.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_router_routing_registers_image_with_effective_thread_scope(
        self,
        tmp_path: Path,
    ) -> None:
        """Router should register routed image attachments using outgoing thread scope."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "general": AgentConfig(
                        display_name="General",
                        rooms=["!test:localhost"],
                        thread_mode="room",
                    ),
                },
            ),
            tmp_path,
        )
        runtime_paths = runtime_paths_for(config)
        ids = entity_ids(config, runtime_paths)
        room = nio.MatrixRoom(room_id="!test:localhost", own_user_id="@mindroom_router:localhost")
        event = nio.RoomMessageImage.from_dict(
            {
                "event_id": "$image_route",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "content": {
                    "msgtype": "m.image",
                    "body": "photo.jpg",
                    "url": "mxc://localhost/test_image",
                    "info": {"mimetype": "image/jpeg"},
                },
            },
        )

        attachment_record = MagicMock()
        attachment_record.attachment_id = _attachment_id_for_event("$image_route")
        normalizer = MagicMock()
        normalizer.register_routed_attachment = AsyncMock(return_value=attachment_record.attachment_id)
        turn_policy = MagicMock()
        turn_policy.responder_candidates_for_room = AsyncMock(return_value=[ids["general"]])
        ingress = MagicMock()
        ingress.managed_entity_name_for_sender.side_effect = lambda sender: (
            "general" if sender == ids["general"].full_id else None
        )
        ingress.sender_is_trusted_for_ingress_metadata.return_value = False
        ingress.classify.return_value.restrictions = TurnRestrictions()
        resolver = MagicMock()
        resolver.build_message_target.return_value = MessageTarget.resolve(room.room_id, None, event.event_id)
        source_turn = TurnRecord.create([event.event_id])
        visible_responses = MagicMock()
        visible_responses.settle_deleted_sources = AsyncMock(return_value=False)
        visible_responses.settle_source_events_ignored = AsyncMock()
        turn_store = MagicMock()
        turn_store.get_turn_record = AsyncMock(return_value=None)
        turn_store.attach_response_context.return_value = source_turn
        turn_store.record_pending_turn = AsyncMock(return_value=SimpleNamespace(record=source_turn))
        turn_store.record_placeholder = AsyncMock()
        turn_store.record_responded_turn = AsyncMock()
        turn_store.prepared_voice_for_source = AsyncMock(return_value=None)
        delivery_gateway = MagicMock()
        delivery_gateway.send_route = AsyncMock(return_value="$route")

        await execute_router_relay(
            SimpleNamespace(
                runtime=BotRuntimeState(orchestrator=ready_runtime(config, runtime_paths)),
                runtime_paths=runtime_paths,
                logger=MagicMock(),
                agent_name="router",
                turn_policy=turn_policy,
                ingress=ingress,
                resolver=resolver,
                turn_store=turn_store,
                visible_responses=visible_responses,
                delivery_gateway=delivery_gateway,
                normalizer=normalizer,
            ),
            room=room,
            event=prepare_media_ingress(event),
            thread_history=[],
            thread_id=None,
            message="[Attached image]",
            requester_user_id="@user:localhost",
            restrictions=TurnRestrictions(),
            extra_content={ORIGINAL_SENDER_KEY: "@user:localhost"},
        )

        normalizer.register_routed_attachment.assert_awaited_once()
        assert normalizer.register_routed_attachment.await_args.kwargs["thread_id"] is None
        route = delivery_gateway.send_route.await_args.args[1]
        assert route[ATTACHMENT_IDS_KEY] == [attachment_record.attachment_id]

    @pytest.mark.asyncio
    async def test_multi_agent_file_event_registers_attachment_once(self, tmp_path: Path) -> None:
        """A file event in a multi-responder room should register exactly one attachment."""
        config = _runtime_bound_config(
            with_current_room_member_access(
                Config(
                    agents={
                        "general": AgentConfig(display_name="General", rooms=["!test:localhost"]),
                        "calculator": AgentConfig(display_name="Calculator", rooms=["!test:localhost"]),
                    },
                    authorization={},
                ),
            ),
            tmp_path,
        )
        router_bot = make_test_agent_bot(
            AgentMatrixUser(
                agent_name="router",
                user_id="@mindroom_router:localhost",
                display_name="Router",
                password=TEST_PASSWORD,
                access_token="mock_test_token",  # noqa: S106
            ),
            config=config,
            runtime_paths=runtime_paths_for(config),
        )
        general_bot = make_test_agent_bot(
            AgentMatrixUser(
                agent_name="general",
                user_id="@mindroom_general:localhost",
                display_name="General",
                password=TEST_PASSWORD,
                access_token="mock_test_token",  # noqa: S106
            ),
            config=config,
            runtime_paths=runtime_paths_for(config),
        )

        router_bot.client = AsyncMock()
        general_bot.client = AsyncMock()
        router_send_response = AsyncMock(return_value="$route")
        install_send_response_mock(router_bot, router_send_response)
        general_generate_response = AsyncMock()
        install_generate_response_mock(general_bot, general_generate_response)

        router_room = nio.MatrixRoom(room_id="!test:localhost", own_user_id="@mindroom_router:localhost")
        general_room = nio.MatrixRoom(room_id="!test:localhost", own_user_id="@mindroom_general:localhost")
        room_users = {
            "@mindroom_router:localhost": nio.MatrixUser("@mindroom_router:localhost"),
            "@mindroom_general:localhost": nio.MatrixUser("@mindroom_general:localhost"),
            "@mindroom_calculator:localhost": nio.MatrixUser("@mindroom_calculator:localhost"),
            "@user:localhost": nio.MatrixUser("@user:localhost"),
        }
        router_room.users = room_users
        general_room.users = room_users

        file_event = nio.RoomMessageFile.from_dict(
            {
                "event_id": "$file_once",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "content": {
                    "msgtype": "m.file",
                    "body": "report.pdf",
                    "url": "mxc://localhost/file_once",
                    "info": {"mimetype": "application/pdf"},
                },
            },
        )

        attachment_record = _registered_pdf(tmp_path, router_room.room_id, file_event.event_id)

        with (
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
            patch(
                "mindroom.turn_policy.decide_team_formation",
                new_callable=MagicMock,
                return_value=TeamResolution.none(),
            ),
            patch(
                "mindroom.router.relay.suggest_responder_for_message",
                new_callable=AsyncMock,
                return_value=ResponderSelection("general"),
            ),
            patch(
                "mindroom.inbound_turn_normalizer.register_matrix_media_attachment",
                new_callable=AsyncMock,
                return_value=attachment_record,
            ) as mock_register,
        ):
            await router_bot._on_media_message(router_room, file_event)
            await general_bot._on_media_message(general_room, file_event)
            await drain_coalescing(router_bot, general_bot)

        mock_register.assert_awaited_once()
        assert mock_register.await_args.kwargs["room_id"] == "!test:localhost"
        assert mock_register.await_args.kwargs["thread_id"] == "$file_once"
        general_generate_response.assert_not_called()

    @pytest.mark.asyncio
    async def test_router_dispatch_parity_text_and_image_route_under_same_conditions(self, tmp_path: Path) -> None:
        """Router should route both text and image when the decision context is equivalent."""
        agent_user = _owner_user()
        config = _config(tmp_path, "calculator", "general")
        bot = make_test_agent_bot(agent_user, config=config, runtime_paths=runtime_paths_for(config))
        _wrap_extracted_collaborators(bot)
        bot.client = AsyncMock()

        room = _router_room(bot.matrix_id.full_id)

        text_event = self._make_handler_event("message", sender="@user:localhost", event_id="$route_text")
        text_event.body = "help me"
        text_event.source = {"content": {"body": "help me"}}

        image_event = self._make_handler_event("image", sender="@user:localhost", event_id="$route_img")
        image_event.body = "image.jpg"
        image_event.source = {"content": {"body": "image.jpg"}}

        with (
            patch(
                "mindroom.turns.dispatch.execute_router_relay",
                new_callable=AsyncMock,
                return_value=None,
            ) as mock_relay,
            patch("mindroom.turn_policy.get_agents_in_thread", return_value=[]),
            patch("mindroom.turn_policy.thread_requires_explicit_agent_targeting", return_value=False),
            patch(
                "mindroom.turn_policy.classify_responder_candidates_from_cached_room",
                return_value=_candidates(config, "calculator", "general"),
            ),
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
            patch("mindroom.dispatch_handoff.extract_media_caption", return_value="[Attached image]"),
        ):
            await bot._on_message(room, text_event)
            await drain_coalescing(bot)
            await bot._on_media_message(room, image_event)
            await drain_coalescing(bot)

        assert mock_relay.await_count == 2
        first_call = mock_relay.await_args_list[0].kwargs
        second_call = mock_relay.await_args_list[1].kwargs
        assert first_call["requester_user_id"] == "@user:localhost"
        assert first_call["message"] is None
        assert second_call["requester_user_id"] == "@user:localhost"
        assert second_call["message"] == "[Attached image]"

    @pytest.mark.asyncio
    async def test_router_relays_scheduled_history_limit_to_selected_agent(self, tmp_path: Path) -> None:
        """A scheduled fire routed by the router carries its history cap through the handoff."""
        agent_user = _owner_user()
        config = _config(tmp_path, "calculator", "general")
        bot = make_test_agent_bot(agent_user, config=config, runtime_paths=runtime_paths_for(config))
        _wrap_extracted_collaborators(bot)
        bot.client = AsyncMock()

        room = _router_room(bot.matrix_id.full_id)
        event = self._make_handler_event(
            "message",
            sender="@mindroom_router:localhost",
            event_id="$scheduled_route_text",
        )
        event.body = "⏰ [Automated Task]\nhelp me"
        event.source = {
            "content": {
                "body": event.body,
                SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
                ORIGINAL_SENDER_KEY: "@user:localhost",
                SCHEDULED_HISTORY_LIMIT_KEY: 4,
            },
        }

        with (
            patch(
                "mindroom.turns.dispatch.execute_router_relay",
                new_callable=AsyncMock,
                return_value=None,
            ) as mock_relay,
            patch("mindroom.turn_policy.get_agents_in_thread", return_value=[]),
            patch("mindroom.turn_policy.thread_requires_explicit_agent_targeting", return_value=False),
            patch(
                "mindroom.turn_policy.classify_responder_candidates_from_cached_room",
                return_value=_candidates(config, "calculator", "general"),
            ),
        ):
            await bot._on_message(room, event)
            await drain_coalescing(bot)

        mock_relay.assert_awaited_once()
        call = mock_relay.await_args.kwargs
        assert call["requester_user_id"] == "@user:localhost"
        assert call["extra_content"] == {
            ORIGINAL_SENDER_KEY: "@user:localhost",
            SCHEDULED_HISTORY_LIMIT_KEY: 4,
        }

    @pytest.mark.asyncio
    async def test_scheduled_router_handoff_carries_the_task_in_its_body(self, tmp_path: Path) -> None:
        """The selected responder must receive the scheduled task as its current prompt."""
        agent_user = _owner_user()
        config = _config(tmp_path, "general")
        bot = make_test_agent_bot(agent_user, config=config, runtime_paths=runtime_paths_for(config))
        _wrap_extracted_collaborators(bot)
        bot.client = AsyncMock()
        send_response = AsyncMock(return_value="$handoff")
        install_send_response_mock(bot, send_response)
        bot._turn_policy.responder_candidates_for_room = AsyncMock(
            return_value=[entity_ids(config, runtime_paths_for(config))["general"]],
        )

        room = nio.MatrixRoom(room_id="!test:localhost", own_user_id="@mindroom_router:localhost")
        event = nio.RoomMessageText.from_dict(
            {
                "event_id": "$scheduled",
                "sender": "@mindroom_router:localhost",
                "origin_server_ts": 1234567890,
                "content": {"msgtype": "m.text", "body": "⏰ [Automated Task]\nPoll the queue"},
            },
        )

        await execute_router_relay(
            bot._turn_dispatcher.deps,
            room=room,
            event=event,
            thread_history=[],
            requester_user_id="@user:localhost",
            restrictions=TurnRestrictions(),
        )

        route = bot._delivery_gateway.send_route.await_args.args[1]
        assert route["body"] == "⏰ [Automated Task]\nPoll the queue"
        assert route[ROUTE_EVENT_TYPE]["event_ids"] == ["$scheduled"]
        send_response.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_router_delivery_without_event_raises_for_durable_retry(self, tmp_path: Path) -> None:
        """A route without a Matrix event must return the source to durable retry."""
        agent_user = _owner_user()
        config = _config(tmp_path, "general")
        bot = make_test_agent_bot(agent_user, config=config, runtime_paths=runtime_paths_for(config))
        _wrap_extracted_collaborators(bot)
        bot.client = AsyncMock()
        install_send_response_mock(bot, AsyncMock())
        bot._delivery_gateway.send_route.return_value = None
        bot._turn_policy.responder_candidates_for_room = AsyncMock(
            return_value=[entity_ids(config, runtime_paths_for(config))["general"]],
        )
        room = nio.MatrixRoom(room_id="!test:localhost", own_user_id=agent_user.user_id)
        event = nio.RoomMessageText.from_dict(
            {
                "event_id": "$route-failed",
                "sender": "@user:localhost",
                "origin_server_ts": 1234567890,
                "content": {"msgtype": "m.text", "body": "Route this"},
            },
        )

        with pytest.raises(RuntimeError, match="Failed to route to entity 'general'"):
            await execute_router_relay(
                bot._turn_dispatcher.deps,
                room=room,
                event=event,
                thread_history=[],
                requester_user_id="@user:localhost",
                restrictions=TurnRestrictions(),
            )

        assert not await bot._turn_store.is_handled(room.room_id, event.event_id)

    @pytest.mark.asyncio
    async def test_router_dispatch_parity_text_and_image_skip_under_same_conditions(self, tmp_path: Path) -> None:
        """Router should skip routing both text and image in single-agent-visible rooms."""
        agent_user = _owner_user()
        config = _config(tmp_path, "calculator")
        bot = make_test_agent_bot(agent_user, config=config, runtime_paths=runtime_paths_for(config))
        _wrap_extracted_collaborators(bot)
        bot.client = AsyncMock()

        room = MagicMock(spec=nio.MatrixRoom)
        room.room_id = "!test:localhost"
        room.members_synced = True
        room.canonical_alias = None
        room.users = {
            "@mindroom_router:localhost": MagicMock(),
            "@mindroom_calculator:localhost": MagicMock(),
            "@user:localhost": MagicMock(),
        }

        text_event = self._make_handler_event("message", sender="@user:localhost", event_id="$skip_text")
        image_event = self._make_handler_event("image", sender="@user:localhost", event_id="$skip_img")

        with (
            patch(
                "mindroom.turns.dispatch.execute_router_relay",
                new_callable=AsyncMock,
                return_value=None,
            ) as mock_relay,
            patch("mindroom.turn_policy.get_agents_in_thread", return_value=[]),
            patch("mindroom.turn_policy.thread_requires_explicit_agent_targeting", return_value=False),
            patch(
                "mindroom.turn_policy.classify_responder_candidates_from_cached_room",
                return_value=_candidates(config, "calculator"),
            ),
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
            patch("mindroom.dispatch_handoff.extract_media_caption", return_value="[Attached image]"),
        ):
            await bot._on_message(room, text_event)
            await drain_coalescing(bot)
            await bot._on_media_message(room, image_event)
            await drain_coalescing(bot)

        mock_relay.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_mention_of_only_the_owner_account_gets_no_message(self, tmp_path: Path) -> None:
        """The owner account posts no guidance: a message that mentions only it gets nothing from it."""
        agent_user = _owner_user()
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(agent_user, config=config, runtime_paths=runtime_paths_for(config))
        _wrap_extracted_collaborators(bot)
        bot.client = AsyncMock()
        bot.client.room_send.return_value = _room_send_response("$router_guidance")

        room = MagicMock(spec=nio.MatrixRoom)
        room.room_id = "!test:localhost"
        room.members_synced = True
        room.canonical_alias = None
        room.encrypted = False
        room.users = {
            "@mindroom_router:localhost": MagicMock(),
            "@mindroom_calculator:localhost": MagicMock(),
            "@mindroom_general:localhost": MagicMock(),
            "@user:localhost": MagicMock(),
        }
        bot.client.rooms = {room.room_id: room}

        event = self._make_handler_event("message", sender="@user:localhost", event_id="$router_only")
        event.body = "@mindroom_router:localhost help me"
        event.source = {
            "content": {
                "body": event.body,
                "m.mentions": {"user_ids": ["@mindroom_router:localhost"]},
            },
        }

        with (
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
        ):
            await bot._on_message(room, event)
            await drain_coalescing(bot)

        bot.client.room_send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_agent_receives_images_from_thread_root_after_routing(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """After router routes an image, the selected agent should resolve it via attachments."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = AsyncMock()

        generate_response = AsyncMock(return_value="$response")
        install_generate_response_mock(bot, generate_response)

        # Simulate the routing mention event in a thread rooted at the image
        room = nio.MatrixRoom(room_id="!test:localhost", own_user_id="@mindroom_calculator:localhost")

        bot._conversation_resolver.extract_dispatch_context = AsyncMock(
            return_value=MessageContext(
                am_i_mentioned=True,
                is_thread=True,
                thread_id="$img_root",
                thread_history=ThreadHistoryResult([], is_full_history=True),
                mentioned_agents=[mock_agent_user.matrix_id],
                has_non_agent_mentions=False,
            ),
        )

        event = nio.RoomMessageText.from_dict(
            {
                "event_id": "$router_mention",
                "sender": "@mindroom_router:localhost",
                "origin_server_ts": 1234567890,
                "content": {
                    "msgtype": "m.text",
                    "body": "@calculator could you help with this?",
                    "m.relates_to": {"rel_type": "m.thread", "event_id": "$img_root"},
                },
            },
        )

        with (
            patch("mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room", return_value=True),
            patch("mindroom.turn_policy.get_agents_in_thread", return_value=[]),
            patch(
                "mindroom.turn_policy.classify_responder_candidates_from_cached_room",
                return_value=ResponderCandidatePermissions([], []),
            ),
            patch(
                "mindroom.inbound_turn_normalizer.resolve_thread_attachment_ids",
                new_callable=AsyncMock,
                return_value=["att_img_root"],
            ) as mock_resolve_attachment_ids,
            patch(
                "mindroom.inbound_turn_normalizer.resolve_scoped_attachments",
                return_value=[_attachment_record_stub("att_img_root")],
            ),
            patch(
                "mindroom.turn_policy.decide_team_formation",
                new_callable=MagicMock,
                return_value=TeamResolution.none(),
            ),
            patch("mindroom.turn_policy.decide_agent_response", return_value=AgentResponseDecision(True)),
        ):
            await bot._on_message(room, event)
            await drain_coalescing(bot)

        mock_resolve_attachment_ids.assert_awaited_once()
        generate_response.assert_awaited_once()
        call_kwargs = generate_response.call_args.kwargs
        # The root image is a thread-history attachment now, so it is pinned to
        # its history message instead of riding the current-turn media inputs.
        assert list(call_kwargs["media"].images) == []
        assert call_kwargs["attachment_ids"] == ["att_img_root"]
        assert call_kwargs["model_prompt"] is None
