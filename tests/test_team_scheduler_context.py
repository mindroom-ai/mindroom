"""Tests for scheduler context propagation in team response flows."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest

from mindroom.cancellation import _SYNC_RESTART_CANCEL_MSG
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, RouterConfig
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND
from mindroom.hooks.context import MessageEnvelope
from mindroom.matrix.content_keys import STREAM_STATUS_ERROR, STREAM_STATUS_KEY
from mindroom.matrix.users import AgentMatrixUser
from mindroom.message_target import MessageTarget
from mindroom.reply_presentation import _RESTART_INTERRUPTED_RESPONSE_NOTE, Segment
from mindroom.reply_presentation import INTERRUPTED_RESPONSE_NOTE as _INTERRUPTED_RESPONSE_NOTE
from mindroom.reply_turn.locked_turn import LockedTurns
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_sources import ResponseSources
from mindroom.streaming import StreamCompletion
from mindroom.tool_system.context_scope import get_tool_runtime_context
from tests.access_schema_support import with_current_room_member_access
from tests.bot_helpers import make_test_agent_bot, unique_room_send_responses
from tests.identity_helpers import entity_ids
from tests.runtime_fixture_helpers import (
    TEST_ACCESS_TOKEN,
    bind_runtime_paths,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.support.common import TEST_PASSWORD
from tests.support.turn_deps import install_runtime_journal_support
from tests.support.turn_inputs import message_origin
from tests.support.turn_mocks import patch_response_runner_module

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.final_delivery import FinalDeliveryOutcome
    from mindroom.response_turn import ResponseTurnContext, TurnSinks
    from mindroom.teams.envelope import TeamTurnSpec


@asynccontextmanager
async def _noop_typing_indicator(*_args: object, **_kwargs: object) -> AsyncIterator[None]:
    yield


def _response_envelope() -> MessageEnvelope:
    return MessageEnvelope(
        source_event_id="$user_event",
        target=MessageTarget.resolve("!team:localhost", "$thread_root", "$user_event"),
        body="Please coordinate and schedule a reminder",
        attachment_ids=(),
        mentioned_agents=(),
        agent_name="general",
        origin=message_origin(
            sender_id="@user:localhost",
            requester_id="@user:localhost",
            source_kind=MESSAGE_SOURCE_KIND,
        ),
    )


def _make_bot(tmp_path: Path) -> AgentBot:
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        with_current_room_member_access(
            Config(
                agents={
                    "general": AgentConfig(display_name="General Agent", rooms=["!team:localhost"]),
                    "research": AgentConfig(display_name="Research Agent", rooms=["!team:localhost"]),
                },
                models={"default": ModelConfig(provider="ollama", id="test-model")},
                router=RouterConfig(model="default"),
            ),
        ),
        runtime_paths,
    )
    agent_user = AgentMatrixUser(
        agent_name="general",
        user_id=entity_ids(config, runtime_paths)["general"].full_id,
        display_name="General Agent",
        password=TEST_PASSWORD,
        access_token=TEST_ACCESS_TOKEN,
    )
    bot = make_test_agent_bot(
        agent_user=agent_user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!team:localhost"],
    )
    bot.client = make_matrix_client_mock(user_id=agent_user.user_id)
    return install_runtime_journal_support(bot)


_MEMBER_NAMES = ["general", "research"]


def _request(correlation_id: str, prompt: str = "Please coordinate and schedule a reminder") -> ResponseRequest:
    """Return the team reply request for the user's event in the team thread."""
    return ResponseRequest(
        sources=ResponseSources(
            pending_event_ids=("$user_event",),
            logical_source_event_ids=("$user_event",),
        ),
        thread_history=[],
        prompt=prompt,
        user_id="@user:localhost",
        response_envelope=_response_envelope(),
        correlation_id=correlation_id,
    )


async def _run_response_directly(**kwargs: object) -> FinalDeliveryOutcome:
    """Run the response attempt without the cancellable-response wrapper."""
    response_function = kwargs["response_function"]
    return await response_function(None)


def _assert_scheduled_team_turn(turns: list[tuple[bool, ResponseTurnContext]]) -> None:
    """Assert the team entry ran once inside the tool context, in the thread's session, for the requester."""
    [(has_tool_context, ctx)] = turns
    assert has_tool_context
    assert ctx.session_id == "!team:localhost:$thread_root"
    assert ctx.requester_id == "@user:localhost"
    assert isinstance(ctx.run_id, str)
    assert ctx.run_id


@pytest.mark.asyncio
async def test_team_non_streaming_has_scheduler_context(tmp_path: Path) -> None:
    """Team non-streaming flow should expose scheduler context to tool calls."""
    bot = _make_bot(tmp_path)
    turns: list[tuple[bool, ResponseTurnContext]] = []

    async def fake_team_response_stream(
        _spec: TeamTurnSpec,
        ctx: ResponseTurnContext,
        *,
        sinks: TurnSinks,  # noqa: ARG001
    ) -> AsyncIterator[str]:
        turns.append((get_tool_runtime_context() is not None, ctx))
        yield "team non-streaming response"

    with (
        patch.object(
            LockedTurns,
            "_run_cancellable_response",
            new=AsyncMock(side_effect=_run_response_directly),
        ),
        patch_response_runner_module(
            should_use_streaming=AsyncMock(return_value=False),
            team_response_stream=fake_team_response_stream,
            typing_indicator=_noop_typing_indicator,
        ),
    ):
        await bot._response_runner.generate_team_response_helper(
            _request("corr-team-non-streaming"),
            member_names=_MEMBER_NAMES,
            team_mode="coordinate",
        )

    _assert_scheduled_team_turn(turns)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cancel_args", "interrupted_body", "correlation_id"),
    [
        pytest.param((), _INTERRUPTED_RESPONSE_NOTE, "corr-team-cancelled", id="cancellation"),
        pytest.param(
            (_SYNC_RESTART_CANCEL_MSG,),
            _RESTART_INTERRUPTED_RESPONSE_NOTE,
            "corr-team-restart",
            id="sync-restart",
        ),
    ],
)
async def test_team_non_streaming_interruption_edits_placeholder_with_its_note(
    tmp_path: Path,
    cancel_args: tuple[str, ...],
    interrupted_body: str,
    correlation_id: str,
) -> None:
    """An interrupted team reply replaces its thinking placeholder with the interruption note.

    A sync restart marks the placeholder as interrupted by the restart, not user-cancelled.
    """
    bot = _make_bot(tmp_path)
    unique_room_send_responses(bot.client)

    async def fake_team_response_stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        raise asyncio.CancelledError(*cancel_args)
        yield

    with patch_response_runner_module(
        should_use_streaming=AsyncMock(return_value=False),
        team_response_stream=fake_team_response_stream,
        typing_indicator=_noop_typing_indicator,
    ):
        await bot._response_runner.generate_team_response_helper(
            _request(correlation_id),
            member_names=_MEMBER_NAMES,
            team_mode="coordinate",
        )

    # The team reply's placeholder is edited into the interruption note.
    edit = bot.client.room_send.await_args_list[-1].kwargs["content"]
    assert edit["m.relates_to"] == {"rel_type": "m.replace", "event_id": "$sent1"}
    assert edit["m.new_content"]["body"] == interrupted_body
    assert edit["m.new_content"][STREAM_STATUS_KEY] == STREAM_STATUS_ERROR


@pytest.mark.asyncio
async def test_team_streaming_has_scheduler_context(tmp_path: Path) -> None:
    """Team streaming flow should expose scheduler context to tool calls."""
    bot = _make_bot(tmp_path)

    async def fake_send_streaming_response(*args: object, **_kwargs: object) -> StreamCompletion:
        response_stream = args[4]
        chunks = [str(chunk) async for chunk in response_stream]
        return StreamCompletion(
            span=Segment(kind="answer", text="".join(chunks)),
            event_id="$stream_event",
            acknowledged_body="".join(chunks),
            acknowledged_visible_state="visible_body",
        )

    turns: list[tuple[bool, ResponseTurnContext]] = []

    async def fake_team_response_stream(
        _spec: TeamTurnSpec,
        ctx: ResponseTurnContext,
        *,
        sinks: TurnSinks,  # noqa: ARG001
    ) -> AsyncIterator[str]:
        turns.append((get_tool_runtime_context() is not None, ctx))
        yield "stream chunk"

    with (
        patch.object(
            LockedTurns,
            "_run_cancellable_response",
            new=AsyncMock(side_effect=_run_response_directly),
        ),
        patch(
            "mindroom.delivery_gateway.send_streaming_response",
            new=AsyncMock(side_effect=fake_send_streaming_response),
        ),
        patch_response_runner_module(
            should_use_streaming=AsyncMock(return_value=True),
            team_response_stream=fake_team_response_stream,
            typing_indicator=_noop_typing_indicator,
        ),
    ):
        await bot._response_runner.generate_team_response_helper(
            _request("corr-team-streaming", prompt="Please collaborate and schedule a reminder"),
            member_names=_MEMBER_NAMES,
            team_mode="collaborate",
        )

    _assert_scheduled_team_turn(turns)


@pytest.mark.asyncio
async def test_team_late_cancellation_after_its_answer_is_visible_lets_post_effects_finish(tmp_path: Path) -> None:
    """A cancel that arrives while a visible team answer's post-effects run does not lose the answer or its effects."""
    bot = _make_bot(tmp_path)
    unique_room_send_responses(bot.client)
    started = asyncio.Event()
    release = asyncio.Event()

    async def fake_post_effects(*_args: object, **_kwargs: object) -> None:
        started.set()
        await release.wait()

    async def fake_team_response_stream(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        yield "team non-streaming response"

    with (
        patch.object(
            LockedTurns,
            "_run_cancellable_response",
            new=AsyncMock(side_effect=_run_response_directly),
        ),
        patch_response_runner_module(
            should_use_streaming=AsyncMock(return_value=False),
            team_response_stream=fake_team_response_stream,
            apply_post_response_effects=AsyncMock(side_effect=fake_post_effects),
            typing_indicator=_noop_typing_indicator,
        ),
    ):
        task = asyncio.create_task(
            bot._response_runner.generate_team_response_helper(
                _request("corr-team-late-cancel"),
                member_names=_MEMBER_NAMES,
                team_mode="coordinate",
            ),
        )
        await started.wait()
        task.cancel()
        release.set()
        assert await task is not None
