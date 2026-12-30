"""Shared bot/request scaffolding for the focused ResponseRunner test modules."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Literal, cast
from unittest.mock import AsyncMock

from mindroom.cancellation import classify_cancel_source
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.final_delivery import Cancelled, Completed, FinalDeliveryOutcome
from mindroom.hooks.context import MessageEnvelope
from mindroom.llm.runs import RunStatus
from mindroom.matrix.users import AgentMatrixUser
from mindroom.message_target import MessageTarget
from mindroom.reply_lifecycle import SpanOutcome
from mindroom.reply_presentation import Segment
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_sources import ResponseSources
from mindroom.streaming import StreamCompletion
from mindroom.tool_system.events import FailedReply
from tests.access_schema_support import with_current_room_member_access
from tests.bot_helpers import _handled_response_event_id, _matrix_room, make_test_agent_bot
from tests.bot_helpers import _noop_typing_indicator as _noop_typing  # noqa: F401
from tests.response_attempt_helpers import install_direct_response_admission
from tests.runtime_fixture_helpers import bind_runtime_paths, make_matrix_client_mock, test_runtime_paths
from tests.support.common import TEST_PASSWORD
from tests.support.turn_deps import install_runtime_journal_support, wrap_extracted_collaborators
from tests.support.turn_inputs import message_origin

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.history.turn_recorder import TurnRecorder
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.response_runner import ResponseRunner
    from mindroom.response_turn import TurnSinks


def _config(tmp_path: Path) -> Config:
    return bind_runtime_paths(
        with_current_room_member_access(
            Config(
                agents={"general": AgentConfig(display_name="General", rooms=["!room:localhost"])},
                teams={},
                models={"default": ModelConfig(provider="openai", id="test-model")},
                # A finished response would otherwise persist memory through a real embedding request.
                memory={"backend": "none"},
            ),
        ),
        test_runtime_paths(tmp_path),
    )


def _bot(
    tmp_path: Path,
    *,
    journal_store: EventJournalStore | None = None,
    config: Config | None = None,
    runtime_paths: RuntimePaths | None = None,
) -> AgentBot:
    config = config or _config(tmp_path)
    agent_user = AgentMatrixUser(
        agent_name="general",
        password=TEST_PASSWORD,
        display_name="General",
        user_id="@mindroom_general:localhost",
    )
    bot = make_test_agent_bot(
        agent_user,
        config,
        runtime_paths,
        rooms=["!room:localhost"],
        journal_store=journal_store,
    )
    install_direct_response_admission(bot)
    bot.client = make_matrix_client_mock(user_id="@mindroom_general:localhost")
    bot.client.rooms["!room:localhost"] = _matrix_room(
        "!room:localhost",
        agent_user.user_id,
        user_ids=(agent_user.user_id, "@user:localhost"),
    )
    install_runtime_journal_support(bot)
    wrap_extracted_collaborators(bot)
    return bot


def _target(*, thread_id: str | None = None, reply_to_event_id: str = "$event") -> MessageTarget:
    return MessageTarget.resolve(
        room_id="!room:localhost",
        thread_id=thread_id,
        reply_to_event_id=reply_to_event_id,
        room_mode=thread_id is None,
    )


def _envelope(target: MessageTarget, *, source_event_id: str = "$event") -> MessageEnvelope:
    return MessageEnvelope(
        source_event_id=source_event_id,
        target=target,
        body="hello",
        attachment_ids=(),
        mentioned_agents=(),
        agent_name="general",
        origin=message_origin(sender_id="@user:localhost", requester_id="@user:localhost", source_kind="message"),
    )


def _plain_request(target: MessageTarget, *, source_event_id: str = "$event") -> ResponseRequest:
    return ResponseRequest(
        thread_history=[],
        prompt="hello",
        user_id="@user:localhost",
        response_envelope=_envelope(target, source_event_id=source_event_id),
        sources=ResponseSources(
            pending_event_ids=(source_event_id,),
            logical_source_event_ids=(source_event_id,),
        ),
    )


def streamed_answer(answer: Callable[..., Awaitable[str]]) -> Callable[..., AsyncIterator[str]]:
    """Return a turn stream (``stream_agent_response`` or ``team_response_stream``) that yields ``answer``'s text.

    ``answer`` receives the stream's arguments; like the turn driver, the stream records the turn completed before it
    yields the text that ends it.
    """

    async def stream(*args: object, sinks: TurnSinks | None = None, **kwargs: object) -> AsyncIterator[str]:
        text = await answer(*args, sinks=sinks, **kwargs)
        if sinks is not None and sinks.turn_recorder is not None:
            sinks.turn_recorder.record_completed(
                run_id=None,
                run_metadata=None,
                assistant_text=text,
                completed_tools=(),
            )
        yield text

    return stream


def failed_answer(text: str) -> Callable[..., AsyncIterator[FailedReply]]:
    """Return a turn stream whose model fails, ending in ``text`` as the reply shown in place of an answer.

    Like the turn driver after a model error, the stream records the turn interrupted before it yields that reply.
    """

    async def stream(*_args: object, sinks: TurnSinks | None = None, **_kwargs: object) -> AsyncIterator[FailedReply]:
        if sinks is not None and sinks.turn_recorder is not None:
            sinks.turn_recorder.record_interrupted(
                run_id=None,
                run_metadata=None,
                assistant_text="",
                completed_tools=(),
                interrupted_tools=(),
                original_status=RunStatus.error,
            )
        yield FailedReply(text, RuntimeError(text))

    return stream


def stream_completion(
    event_id: str | None = "$stream",
    body: str = "streamed body",
    *,
    visible_body_state: Literal["none", "placeholder_only", "visible_body"] = "visible_body",
) -> StreamCompletion:
    """Return what a stream that ran to its end left in Matrix: its last event and the body it showed."""
    return StreamCompletion(
        span=Segment(kind="answer", text=body if visible_body_state == "visible_body" else ""),
        event_id=event_id,
        acknowledged_body=body,
        acknowledged_visible_state=visible_body_state,
    )


def delivered_turn(delivery: FinalDeliveryOutcome) -> AsyncMock:
    """Return a ``ResponseRunner._deliver_turn`` that records its turn completed, as the turn driver does.

    It delivers ``delivery``; its await arguments name the prepared turn it was given.
    """

    async def deliver(_turn: object, *, recorder: TurnRecorder, **_kwargs: object) -> FinalDeliveryOutcome:
        recorder.record_completed(
            run_id=None,
            run_metadata=None,
            assistant_text=delivery.final_visible_body or "",
            completed_tools=(),
        )
        return delivery

    return AsyncMock(side_effect=deliver)


def attempt_in_place(*, cancel_after: asyncio.Event | None = None) -> AsyncMock:
    """Return a ``LockedTurns._run_cancellable_response`` that runs the turn's attempt with no Stop button.

    Like the attempt runner, it returns a cancellation of the attempt as its ending.
    Given ``cancel_after``, the attempt runs as its own task, which it cancels once that event is set, as a Stop does.
    """

    async def run(**kwargs: object) -> FinalDeliveryOutcome | Cancelled:
        response_function = cast(
            "Callable[[str | None], Coroutine[Any, Any, FinalDeliveryOutcome]]",
            kwargs["response_function"],
        )
        coroutine = response_function(None)
        attempt: Awaitable[FinalDeliveryOutcome] = coroutine
        if cancel_after is not None:
            task = asyncio.create_task(coroutine)
            await cancel_after.wait()
            task.cancel()
            attempt = task
        try:
            return await attempt
        except asyncio.CancelledError as cancelled:
            return Cancelled(classify_cancel_source(cancelled))

    return AsyncMock(side_effect=run)


def completed_outcome(event_id: str = "$response", body: str = "ok") -> FinalDeliveryOutcome:
    """Return a completed delivery that sent ``body`` as ``event_id``."""
    return FinalDeliveryOutcome(
        ending=Completed(),
        event_id=event_id,
        is_visible_response=True,
        final_visible_body=body,
        delivery_kind="sent",
    )


async def recorded_reply_event(bot: AgentBot, source_event_id: str) -> str | None:
    """Return the event the reply answering ``source_event_id`` shows, from its durable record."""
    reply = await bot._reply_runtime.store.replies.for_sources((source_event_id,))
    assert reply is not None
    return reply.event_id


def answering_event(effects: AsyncMock) -> str | None:
    """Return the event that answers the turn, from the one ending its post-response effects received."""
    [call] = effects.await_args_list
    return _handled_response_event_id(call.args[0])


async def turn_left_to_replay(coordinator: ResponseRunner, source_event_id: str = "$user_msg") -> bool:
    """Return whether the turn's span ended without its interruption note, which leaves its sources for a replay."""
    reply = await coordinator.deps.replies.store.replies.for_sources((source_event_id,))
    assert reply is not None
    spans = await coordinator.deps.replies.store.replies.spans(reply.reply_id)
    return spans[-1].outcome not in {SpanOutcome.FAILED, SpanOutcome.CANCELLED}


def assert_interrupted_messages(run: AnyRunRecord, *, response_event_id: str, assistant_body: str) -> None:
    """Assert ``run`` stored the user's ``Hello`` from ``$user_msg`` and the ``assistant_body`` its reply showed."""
    assert run.messages is not None
    assert [message.role for message in run.messages] == ["user", "assistant"]
    assert 'event_id="$user_msg"' in cast("str", run.messages[0].content)
    assert "Hello" in cast("str", run.messages[0].content)
    assert run.metadata is not None
    assert run.metadata["matrix_response_event_id"] == response_event_id
    assert run.messages[1].content == assistant_body
