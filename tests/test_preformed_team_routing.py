"""Tests for predefined team mentions and routing behavior.

These tests ensure that mentioning a predefined team:
- Does NOT trigger router routing
- Does cause the team's bot to respond using its configured team members
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.models import RouterConfig
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.matrix.thread_history_result import thread_history_result
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix_content_keys import STREAM_STATUS_KEY
from mindroom.memory import functions as memory
from mindroom.memory.contracts import MemoryExposure
from mindroom.message_target import MessageTarget
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_sources import ResponseSources
from mindroom.routing_judgment import ResponderSelection
from mindroom.tool_system.plugins import config_plugins, publish_plugins
from mindroom.tool_system.runtime_context import member_tool_scope, tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.turn_origin import TurnIntent
from tests.access_schema_support import with_current_room_member_access
from tests.approval_continuation_helpers import approval_continuation
from tests.bot_helpers import make_test_agent_bot, unique_room_send_responses
from tests.identity_helpers import entity_ids
from tests.memory_plugin_support import memory_provider, memory_turn, record_reply_hooks
from tests.reply_span_helpers import seed_finished_reply
from tests.response_attempt_helpers import install_direct_response_admission
from tests.response_runner_helpers import _plain_request, _target, streamed_answer
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_deps import install_runtime_journal_support
from tests.support.turn_inputs import drain_coalescing, message_origin, request_envelope
from tests.support.turn_mocks import make_visible_message, patch_response_runner_module

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable
    from contextvars import Context
    from pathlib import Path

    from mindroom.response_turn import ResponseTurnContext, TurnSinks
    from mindroom.teams.envelope import TeamTurnSpec


def _bind_runtime_paths(config: Config, tmp_path: Path) -> Config:
    return bind_runtime_paths(config, test_runtime_paths(tmp_path))


async def _empty_event_iterator() -> AsyncGenerator[object]:
    if False:
        yield None


@asynccontextmanager
async def _noop_typing_indicator(*_args: object, **_kwargs: object) -> AsyncGenerator[None]:
    yield


def _make_matrix_client_mock() -> AsyncMock:
    client = make_matrix_client_mock()
    client.room_get_event_relations = MagicMock(return_value=_empty_event_iterator())
    return client


@pytest.fixture
def config_with_team() -> Config:
    """Minimal config with two agents and one predefined team in a room."""
    return with_current_room_member_access(
        Config(
            agents={
                "a1": AgentConfig(display_name="Agent One", role="", rooms=["room_x"]),
                "a2": AgentConfig(display_name="Agent Two", role="", rooms=["room_x"]),
            },
            teams={
                "t1": TeamConfig(
                    display_name="Team One",
                    role="Test preformed team",
                    agents=["a1", "a2"],
                    rooms=["room_x"],
                    mode="coordinate",
                ),
            },
            router=RouterConfig(model="default"),
        ),
    )


def _mock_room(room_id: str, member_ids: list[str]) -> MagicMock:
    room = MagicMock()
    room.room_id = room_id
    room.name = room_id
    room.users = {user_id: nio.MatrixUser(user_id) for user_id in member_ids}
    return room


def _mock_event_with_team_mention(team_user_id: str, body: str = "@team please help") -> MagicMock:
    ev = MagicMock()
    ev.sender = "@user:localhost"
    ev.body = body
    ev.event_id = "$evt1"
    ev.source = {
        "content": {
            "body": body,
            "m.mentions": {"user_ids": [team_user_id]},
        },
    }
    return ev


@pytest.mark.asyncio
async def test_router_does_not_route_when_preformed_team_is_mentioned(config_with_team: Config, tmp_path: Path) -> None:
    """Router must not route if the message mentions a predefined team."""
    config_with_team = _bind_runtime_paths(config_with_team, tmp_path)
    runtime_paths = runtime_paths_for(config_with_team)
    ids = entity_ids(config_with_team, runtime_paths)
    # Router bot setup
    # Use config-derived IDs to match domain in this environment
    router_user = AgentMatrixUser(
        agent_name="router",
        user_id=ids["router"].full_id,
        display_name="Router",
        password="p",  # noqa: S106
    )
    router = make_test_agent_bot(router_user, config_with_team, runtime_paths)
    router.client = _make_matrix_client_mock()
    install_runtime_journal_support(router)

    # Room has router + team + two agents and the human user
    team_user_id = ids["t1"].full_id
    a1_id = ids["a1"].full_id
    a2_id = ids["a2"].full_id
    room = _mock_room("!room:localhost", [router_user.user_id, team_user_id, a1_id, a2_id, "@user:localhost"])

    # Event mentions the team
    event = _mock_event_with_team_mention(team_user_id)

    # Also patch suggest_responder_for_message to detect accidental routing
    with patch(
        "mindroom.router.relay.suggest_responder_for_message",
        new=AsyncMock(return_value=ResponderSelection("a1")),
    ):
        await router._on_message(room, event)

    # Router must not send any message (i.e., must not route)
    router.client.room_send.assert_not_called()


@pytest.mark.asyncio
async def test_preformed_team_bot_responds_when_mentioned(config_with_team: Config, tmp_path: Path) -> None:
    """The team's bot should respond with team response when the team is mentioned."""
    config_with_team = _bind_runtime_paths(config_with_team, tmp_path)
    runtime_paths = runtime_paths_for(config_with_team)
    ids = entity_ids(config_with_team, runtime_paths)
    team_user = AgentMatrixUser(
        agent_name="t1",
        user_id=ids["t1"].full_id,
        display_name="Team One",
        password="p",  # noqa: S106
    )
    config_with_team.defaults.enable_streaming = False
    bot = make_test_agent_bot(
        agent_user=team_user,
        config=config_with_team,
        runtime_paths=runtime_paths,
        rooms=["!room:localhost"],
    )
    install_direct_response_admission(bot)
    bot.client = _make_matrix_client_mock()
    install_runtime_journal_support(bot)

    async def fake_team_response_stream(*_args: Any, **_kwargs: Any) -> AsyncIterator[str]:  # noqa: ANN401
        yield "🤝 Team Response (a1, a2):\n\n**a1**: ok\n\n**a2**: ok"

    team_user_id = ids["t1"].full_id
    room = _mock_room("!room:localhost", [team_user_id, "@user:localhost"])
    event = _mock_event_with_team_mention(team_user_id)

    bot.client.room_send.side_effect = [
        nio.RoomSendResponse.from_dict({"event_id": "$placeholder"}, room.room_id),
        nio.RoomSendResponse.from_dict({"event_id": "$edit"}, room.room_id),
    ]
    with patch_response_runner_module(
        team_response_stream=fake_team_response_stream,
        should_use_streaming=AsyncMock(return_value=False),
        typing_indicator=_noop_typing_indicator,
    ):
        await bot._on_message(room, event)
        await drain_coalescing(bot)

    # Team bot should send a visible pending placeholder and the final team message.
    sent_contents = [call.kwargs["content"] for call in bot.client.room_send.call_args_list]
    assert len(sent_contents) == 2
    assert sent_contents[0][STREAM_STATUS_KEY] == "pending"
    assert sent_contents[0]["body"].startswith("🤝 Team Response: Thinking...")
    assert sent_contents[1]["m.relates_to"]["rel_type"] == "m.replace"
    assert sent_contents[1]["m.new_content"]["body"] == "🤝 Team Response (a1, a2):\n\n**a1**: ok\n\n**a2**: ok"
    bot.client.room_send.side_effect = None


async def _team_memory_saves(
    config: Config,
    tmp_path: Path,
    *,
    entity_name: str = "t1",
    completes: bool = True,
    edited: bool = False,
) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
    """Answer one message as ``entity_name`` with file-memory members and return the conversation saves it queued."""
    config = _bind_runtime_paths(config, tmp_path)
    runtime_paths = runtime_paths_for(config)
    ids = entity_ids(config, runtime_paths)
    config.memory.backend = "mem0"
    config.agents["a1"].memory_backend = "file"
    config.agents["a2"].memory_backend = "file"
    user = AgentMatrixUser(
        agent_name=entity_name,
        user_id=ids[entity_name].full_id,
        display_name=entity_name,
        password="p",  # noqa: S106
    )
    config.defaults.enable_streaming = False
    bot = make_test_agent_bot(
        agent_user=user,
        config=config,
        runtime_paths=runtime_paths,
        rooms=["!room:localhost"],
    )
    bot.client = _make_matrix_client_mock()
    install_runtime_journal_support(bot)

    store_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    scheduled_tasks: list[asyncio.Task[Any]] = []

    async def fake_store_conversation_memory(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        store_calls.append((args, kwargs))

    def schedule_background_task(
        coro: object,
        name: str | None = None,
        owner: object | None = None,  # noqa: ARG001
        context: Context | None = None,
    ) -> asyncio.Task[Any]:
        assert asyncio.iscoroutine(coro)
        task = asyncio.create_task(coro, name=name, context=context)
        scheduled_tasks.append(task)
        return task

    async def team_response_stream(
        _spec: TeamTurnSpec,
        _ctx: ResponseTurnContext,
        *,
        sinks: TurnSinks,
    ) -> AsyncIterator[str]:
        # The turn driver this stream stands in for records how the turn ended.
        assert sinks.turn_recorder is not None
        if completes:
            sinks.turn_recorder.record_completed(
                run_id=None,
                run_metadata=None,
                assistant_text="team response",
                completed_tools=(),
            )
        yield "team response"

    request = ResponseRequest(
        sources=ResponseSources(pending_event_ids=("$evt1",), logical_source_event_ids=("$evt1",)),
        prompt="@team remember this",
        model_prompt="@team remember this\n\nAvailable attachment IDs: att_1",
        thread_history=[make_visible_message(sender="@bob:localhost", body="Earlier note", event_id="$bob1")],
        user_id="@user:localhost",
        response_envelope=request_envelope(
            room_id="!room:localhost",
            reply_to_event_id="$evt1",
            prompt="@team remember this",
            user_id="@user:localhost",
            agent_name=bot.agent_name,
        ),
    )
    with patch_response_runner_module(
        should_use_streaming=AsyncMock(return_value=False),
        typing_indicator=_noop_typing_indicator,
        team_response_stream=team_response_stream,
        store_conversation_memory=fake_store_conversation_memory,
        create_background_task=schedule_background_task,
    ):
        bot.client.room_send.side_effect = [
            nio.RoomSendResponse.from_dict({"event_id": "$placeholder"}, "!room:localhost"),
            nio.RoomSendResponse.from_dict({"event_id": "$edit"}, "!room:localhost"),
        ]
        if edited:
            await bot._edit_regenerator._run_regeneration(request)
        else:
            await bot._response_runner.generate_team_response_helper(
                request,
                member_names=["a1", "a2"],
                team_mode="coordinate",
            )

        if scheduled_tasks:
            await asyncio.gather(*scheduled_tasks)
    return store_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("team", [False, True])
@pytest.mark.parametrize("reads", [False, True])
async def test_reply_save_matches_hooks_and_member_reads(
    config_with_team: Config,
    tmp_path: Path,
    *,
    team: bool,
    reads: bool,
) -> None:
    """Agent and team replies freeze the same ledger their hooks see, even with no contributions."""
    config = _bind_runtime_paths(config_with_team, tmp_path)
    paths = runtime_paths_for(config)
    name = "t1" if team else "a1"
    user = AgentMatrixUser(
        agent_name=name,
        user_id=entity_ids(config, paths)[name].full_id,
        display_name=name,
        password="p",  # noqa: S106
    )
    bot = make_test_agent_bot(user, config, paths, rooms=["!room:localhost"])
    bot.client = _make_matrix_client_mock()
    unique_room_send_responses(bot.client)
    install_runtime_journal_support(bot)
    drafts, delivered = record_reply_hooks(bot)

    async def answer(*_args: object, **_kwargs: object) -> str:
        if reads:
            await memory.search_agent_memories("q", "a1", config, paths)
            if team:
                with member_tool_scope("a2", "default"):
                    await memory.get_agent_memory("m", "a2", config, paths)
        return "answer"

    async with memory_turn(tmp_path, stores_conversations=True) as turn:
        publish_plugins(turn.plugins.generation)
        config.plugins = turn.config.plugins
        config.memory.backend = "plugin:notes"
        request = _plain_request(_target())
        request = replace(request, response_envelope=replace(request.response_envelope, agent_name=name))
        with (
            tool_runtime_context(None),
            patch_response_runner_module(
                should_use_streaming=AsyncMock(return_value=False),
                typing_indicator=_noop_typing_indicator,
                team_response_stream=streamed_answer(answer),
                stream_agent_response=streamed_answer(answer),
            ),
        ):
            if team:
                await bot._response_runner.generate_team_response_helper(
                    request,
                    member_names=["a1", "a2"],
                    team_mode="coordinate",
                )
            else:
                await bot._response_runner.generate_response(request)
            assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS, owner=bot._response_runner.deps.runtime)
        tokens = (["search", "get"] if team else ["search"]) if reads else []
        expected = tuple(MemoryExposure("plugin:notes", token) for token in tokens)
        [draft] = drafts
        [result] = delivered
        calls = memory_provider(turn.plugins).calls
        assert [action for action, *_ in calls] == [*tokens, "store"]
        assert all(ctx.turn_id == request.turn_id for _, ctx, *_ in calls)
        assert draft.turn_id == result.turn_id == request.turn_id
        frozen = calls[-1][1]
        assert frozen.team_name == ("t1" if team else None)
        assert frozen.room_state_snapshot_querier is not None
        assert frozen._exposures is None
        frozen.expose("ignored")
        assert frozen.exposures == draft.memory_exposures == result.memory_exposures == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("edited", [False, True])
async def test_completed_team_reply_saves_the_conversation_to_its_team_memory(
    config_with_team: Config,
    tmp_path: Path,
    edited: bool,
) -> None:
    """A configured team's reply, first or after an edit, saves the conversation once to the team's memory."""
    store_calls = await _team_memory_saves(config_with_team, tmp_path, edited=edited)

    [(args, kwargs)] = store_calls
    assert args[0] == "@team remember this"
    assert args[1] == ["a1", "a2"]
    assert [message.body for message in args[5]] == ["Earlier note"]
    assert kwargs["team_name"] == "t1"
    assert kwargs["source"].room_state_events_querier is not None
    assert kwargs["execution_identity"].requester_id == "@user:localhost"


@pytest.mark.asyncio
async def test_team_reply_that_did_not_complete_saves_no_memory(config_with_team: Config, tmp_path: Path) -> None:
    """Like an agent's, a team's conversation is saved only once its reply completes."""
    assert await _team_memory_saves(config_with_team, tmp_path, completes=False) == []


@pytest.mark.asyncio
async def test_agent_led_team_reply_saves_no_team_memory(config_with_team: Config, tmp_path: Path) -> None:
    """Only a configured team keeps shared memory; an agent answering with other agents adds none."""
    assert await _team_memory_saves(config_with_team, tmp_path, entity_name="a1") == []


@pytest.mark.asyncio
async def test_team_reply_resumed_after_approval_saves_the_conversation(
    config_with_team: Config,
    tmp_path: Path,
) -> None:
    """A team reply that waited for a tool approval saves its conversation when it completes."""
    config = _bind_runtime_paths(config_with_team, tmp_path)
    runtime_paths = runtime_paths_for(config)
    ids = entity_ids(config, runtime_paths)
    bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(agent_name="t1", user_id=ids["t1"].full_id, display_name="t1", password="p"),  # noqa: S106
        config=config,
        runtime_paths=runtime_paths,
        rooms=["!room:localhost"],
    )
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="t1",
        requester_id="@user:localhost",
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )
    continuation = approval_continuation(
        entity_kind="team",
        entity_name="t1",
        team_member_names=("a1", "a2"),
        execution_identity=identity,
        memory_prompt="@team remember this",
    )
    store_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    async def fake_store_conversation_memory(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        store_calls.append((args, kwargs))

    queue = bot._response_runner.approvals._approval_memory_persistence(continuation, [])
    assert queue is not None
    with patch_response_runner_module(store_conversation_memory=fake_store_conversation_memory):
        queue()
        await asyncio.sleep(0)

    [(args, kwargs)] = store_calls
    assert kwargs["team_name"] == "t1"
    assert kwargs["source"].plugins is config_plugins(config, runtime_paths)
    assert kwargs["source"].room_state_events_querier is not None
    assert (
        bot._response_runner.approvals._approval_memory_persistence(replace(continuation, entity_name="gone"), [])
        is None
    )
    assert args[:3] == ("@team remember this", ["a1", "a2"], "session-1")


@pytest.mark.asyncio
async def test_preformed_team_rejection_edits_existing_message(config_with_team: Config, tmp_path: Path) -> None:
    """Configured-team rejection during regeneration should edit the existing response."""
    config_with_team = _bind_runtime_paths(config_with_team, tmp_path)
    runtime_paths = runtime_paths_for(config_with_team)
    ids = entity_ids(config_with_team, runtime_paths)
    team_user = AgentMatrixUser(
        agent_name="t1",
        user_id=ids["t1"].full_id,
        display_name="Team One",
        password="p",  # noqa: S106
    )
    config_with_team.defaults.enable_streaming = False
    bot = make_test_agent_bot(
        agent_user=team_user,
        config=config_with_team,
        runtime_paths=runtime_paths,
        rooms=["!room:localhost"],
    )
    install_direct_response_admission(bot)
    bot.client = _make_matrix_client_mock()
    install_runtime_journal_support(bot)
    bot.orchestrator.unavailable.add("a2")
    room_id = "!room:localhost"
    await seed_finished_reply(
        bot.journal_principal(),
        "$existing_response",
        sources=ResponseSources(pending_event_ids=("$evt1",), logical_source_event_ids=("$evt1",)),
        room_id=room_id,
        thread_id=None,
        entity_name=bot.agent_name,
    )

    with patch(
        "mindroom.delivery_gateway.send_frozen_outcome",
        new=AsyncMock(
            return_value=DeliveredMatrixEvent(
                event_id="$existing_response",
                content_sent={"body": "Team 't1' includes agent 'a2' that could not be materialized for this request."},
            ),
        ),
    ) as mock_edit:
        await bot._edit_regenerator._run_regeneration(
            ResponseRequest(
                sources=ResponseSources(
                    pending_event_ids=("$edit",),
                    logical_source_event_ids=("$evt1",),
                ),
                prompt="@t1 please retry",
                thread_history=[],
                existing_event_id="$existing_response",
                edit_regeneration=True,
                user_id="@user:localhost",
                response_envelope=request_envelope(
                    reply_to_event_id="$edit",
                    target=MessageTarget.resolve(room_id, None, "$evt1"),
                    prompt="@t1 please retry",
                    user_id="@user:localhost",
                    agent_name=bot.agent_name,
                ),
            ),
        )

    # The outbox sends the finished replace event, so the edit target and its
    # text are read out of the envelope rather than off the call.
    mock_edit.assert_awaited_once()
    envelope = mock_edit.await_args.args[2]
    assert envelope["m.relates_to"] == {"rel_type": "m.replace", "event_id": "$existing_response"}
    assert (
        envelope["m.new_content"]["body"]
        == "Team 't1' includes agent 'a2' that could not be materialized for this request."
    )


@pytest.mark.asyncio
async def test_preformed_team_plain_reply_does_not_continue_existing_thread_root(
    config_with_team: Config,
    tmp_path: Path,
) -> None:
    """The team's bot should answer the prompt event instead of following a stale plain-reply target."""
    config_with_team = _bind_runtime_paths(config_with_team, tmp_path)
    runtime_paths = runtime_paths_for(config_with_team)
    ids = entity_ids(config_with_team, runtime_paths)
    team_user = AgentMatrixUser(
        agent_name="t1",
        user_id=ids["t1"].full_id,
        display_name="Team One",
        password="p",  # noqa: S106
    )
    config_with_team.defaults.enable_streaming = False
    bot = make_test_agent_bot(
        agent_user=team_user,
        config=config_with_team,
        runtime_paths=runtime_paths,
        rooms=["!room:localhost"],
    )
    bot.client = _make_matrix_client_mock()
    install_runtime_journal_support(bot)

    team_user_id = ids["t1"].full_id
    room = _mock_room("!room:localhost", [team_user_id, "@user:localhost"])
    event = nio.RoomMessageText.from_dict(
        {
            "event_id": "$evt_plain_reply",
            "sender": "@user:localhost",
            "origin_server_ts": 1234567890,
            "room_id": room.room_id,
            "type": "m.room.message",
            "content": {
                "msgtype": "m.text",
                "body": "@t1 please continue",
                "m.mentions": {"user_ids": [team_user_id]},
                "m.relates_to": {"m.in_reply_to": {"event_id": "$thread_msg"}},
            },
        },
    )

    async def fake_team_response_stream(*_args: Any, **_kwargs: Any) -> AsyncIterator[str]:  # noqa: ANN401
        yield "🤝 Team Response (a1, a2):\n\n**a1**: ok\n\n**a2**: ok"

    with (
        patch_response_runner_module(
            team_response_stream=fake_team_response_stream,
            should_use_streaming=AsyncMock(return_value=False),
            typing_indicator=_noop_typing_indicator,
        ),
        patch.object(
            bot._conversation_resolver,
            "fetch_thread_history",
            new=AsyncMock(return_value=thread_history_result([], is_full_history=True)),
        ),
    ):
        await bot._on_message(room, event)
        await drain_coalescing(bot)

    assert bot.client.room_send.call_count >= 1
    first_content = bot.client.room_send.call_args_list[0].kwargs["content"]
    assert first_content["m.relates_to"]["m.in_reply_to"]["event_id"] == "$evt_plain_reply"
    assert first_content["m.relates_to"]["rel_type"] == "m.thread"
    assert first_content["m.relates_to"]["event_id"] == "$evt_plain_reply"


@pytest.mark.asyncio
async def test_team_does_not_respond_to_different_domain_mention(config_with_team: Config, tmp_path: Path) -> None:
    """The team's bot should NOT respond to mentions of the same username on a different domain.

    This is a security test - @mindroom_t1:evil.org should not trigger @mindroom_t1:localhost.
    """
    config_with_team = _bind_runtime_paths(config_with_team, tmp_path)
    runtime_paths = runtime_paths_for(config_with_team)
    ids = entity_ids(config_with_team, runtime_paths)
    team_user = AgentMatrixUser(
        agent_name="t1",
        user_id=ids["t1"].full_id,
        display_name="Team One",
        password="p",  # noqa: S106
    )
    config_with_team.defaults.enable_streaming = False
    bot = make_test_agent_bot(
        agent_user=team_user,
        config=config_with_team,
        runtime_paths=runtime_paths,
        rooms=["!room:localhost"],
    )
    bot.client = _make_matrix_client_mock()
    install_runtime_journal_support(bot)

    async def fake_team_response_stream(*_args: Any, **_kwargs: Any) -> AsyncIterator[str]:  # noqa: ANN401
        yield "🤝 Team Response (a1, a2): ok"

    # Craft a mention using a DIFFERENT domain than the bot's MatrixID
    # This simulates someone trying to impersonate the team
    other_domain = "evil.org"
    if team_user.matrix_id.domain == other_domain:
        other_domain = "attacker.com"
    mentioned_id = f"@mindroom_t1:{other_domain}"

    room = _mock_room("!room:localhost", [team_user.user_id, "@user:localhost"])
    event = _mock_event_with_team_mention(mentioned_id, body=f"{mentioned_id} ping")

    with patch_response_runner_module(
        team_response_stream=fake_team_response_stream,
        should_use_streaming=AsyncMock(return_value=False),
        typing_indicator=_noop_typing_indicator,
    ):
        await bot._on_message(room, event)

    # Team bot should NOT have responded - different domain!
    assert bot.client.room_send.call_count == 0
    config_with_team = _bind_runtime_paths(config_with_team, tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize(("backend", "saves"), [("mem0", 1), ("file", 0), ("none", 0)])
async def test_only_mem0_built_in_agent_saves_each_conversation(
    config_with_team: Config,
    tmp_path: Path,
    backend: str,
    saves: int,
) -> None:
    """A Mem0 agent saves each completed conversation; a file-memory agent leaves it to auto-flush."""
    config = _bind_runtime_paths(config_with_team, tmp_path)
    config.agents["a1"].memory_backend = backend
    runtime_paths = runtime_paths_for(config)
    ids = entity_ids(config, runtime_paths)
    bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(agent_name="a1", user_id=ids["a1"].full_id, display_name="a1", password="p"),  # noqa: S106
        config=config,
        runtime_paths=runtime_paths,
        rooms=["!room:localhost"],
    )
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="a1",
        requester_id="@user:localhost",
        room_id="!room:localhost",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-1",
    )
    store = AsyncMock()
    queue = bot._response_runner.locked.memory_persistence(
        config=config,
        plugins=config_plugins(config, runtime_paths),
        room_state_events_querier=None,
        room_state_snapshot_querier=None,
        turn_id="turn",
        memory_exposures=[],
        agent_name="a1",
        session_id="session-1",
        execution_identity=identity,
        prompt="remember this",
        thread_history=[],
        user_id="@user:localhost",
        hook_source=None,
        origin=message_origin(),
    )
    # A file-memory agent's conversation is read from storage by auto-flush, so the reply hands nothing off.
    assert (queue is not None) == bool(saves)
    if queue is not None:
        with patch_response_runner_module(store_conversation_memory=store):
            queue()
            await asyncio.sleep(0)

    assert store.await_count == saves


@pytest.mark.asyncio
async def test_job_follow_up_hands_no_prompt_to_memory(
    config_with_team: Config,
    tmp_path: Path,
) -> None:
    """A job follow-up's prompt is MindRoom's instruction, so neither an agent nor a team saves it from the reply path."""
    config = _bind_runtime_paths(config_with_team, tmp_path)
    config.agents["a1"].memory_backend = "mem0"
    runtime_paths = runtime_paths_for(config)
    ids = entity_ids(config, runtime_paths)
    bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(agent_name="t1", user_id=ids["t1"].full_id, display_name="t1", password="p"),  # noqa: S106
        config=config,
        runtime_paths=runtime_paths,
        rooms=["!room:localhost"],
    )
    follow_up = replace(message_origin(), intent=TurnIntent.JOB_FOLLOW_UP)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="t1",
        requester_id="@user:localhost",
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )

    def memory_persistence(agent_name: str | list[str]) -> Callable[[], None] | None:
        return bot._response_runner.locked.memory_persistence(
            config=config,
            plugins=config_plugins(config, runtime_paths),
            room_state_events_querier=None,
            room_state_snapshot_querier=None,
            turn_id="turn",
            memory_exposures=[],
            agent_name=agent_name,
            session_id="session-1",
            execution_identity=identity,
            prompt="Background jobs you started earlier ended.",
            thread_history=[],
            user_id="@user:localhost",
            hook_source=None,
            origin=follow_up,
        )

    assert memory_persistence("a1") is None
    assert memory_persistence(["a1", "a2"]) is None
    continuation = approval_continuation(
        entity_kind="team",
        entity_name="t1",
        team_member_names=("a1", "a2"),
        execution_identity=identity,
        origin=follow_up,
    )
    assert bot._response_runner.approvals._approval_memory_persistence(continuation, []) is None
