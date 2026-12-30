"""Steer, Queue and Auto across two real turns: the stored run, the finished reply, and the follow-up's request.

The first reply runs through the response runner; the waiting message is reserved as ingress reserves it, while the
reply's tool runs, and then handed to the turn dispatcher with that reservation, as the coalescing gate hands it on
once the reply ends. Both replies answer in one room conversation, so one stored session holds both runs.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import AsyncMock, Mock

import nio
import pytest

from mindroom import reply_lifecycle as rl
from mindroom.ai_runtime import EMPTY_RESPONSE_NOTICE
from mindroom.approval import manager as approval_manager
from mindroom.approval.card_actions import shutdown_approval_runtime
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.coalescing import gate as gate_module
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, RoomConfig
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.mid_turn import MidTurnConfig
from mindroom.config.models import ModelConfig
from mindroom.config.participation import ParticipationConfig
from mindroom.constants import (
    MID_TURN_MODE_KEY,
    ORIGINAL_SENDER_KEY,
    ROUTER_AGENT_NAME,
    SOURCE_KIND_KEY,
    SUBMISSION_CONTENT_KEY,
)
from mindroom.conversation_resolver import ConversationResolver
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_replay_guard import has_newer_unresponded_journal_thread_event
from mindroom.dispatch_source import (
    SCHEDULED_SOURCE_KIND,
    SILENT_SCHEDULE_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
)
from mindroom.event_journal.models import (
    EventClass,
    EventKind,
    InboundEvent,
)
from mindroom.hooks.decorators import hook
from mindroom.interactive_models import InteractivePrompt, interactive_prompt_content
from mindroom.llm.provider import Capabilities, ModelSelected, ReasoningDelta, StreamProgress, TextDelta, UsageReported
from mindroom.llm.runs import RunStatus, run_tool_executions
from mindroom.matrix.conversation_reads import projected_visible_messages
from mindroom.matrix.thread_diagnostics import THREAD_HISTORY_DEGRADED_DIAGNOSTIC
from mindroom.matrix.thread_history_result import thread_history_result
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix.visible_body import visible_content_from_content
from mindroom.matrix_content_keys import (
    REASONING_CONTENT_KEY,
    ROUTE_EVENT_TYPE,
    STREAM_STATUS_KEY,
)
from mindroom.mid_turn import MidTurnMode
from mindroom.owner_run_options import restore_owner_run
from mindroom.prompts import QUEUED_MESSAGE_NOTICE_TEXT
from mindroom.response_payload_preparation import _STEER_CONTINUATION_LINE, _steered_follow_up_prompt
from mindroom.routing_judgment import ResponderSelection
from mindroom.teams.presentation import NO_TEAM_RESPONSE
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.follow_ups import follow_up_envelope
from mindroom.tool_system.authoring import Toolkit
from mindroom.turn_origin import TurnIntent
from mindroom.turn_record import RevisionSnapshotChangedError, SourceDisposition, TurnRecord
from mindroom.turn_store import TurnStore
from mindroom.turns.dispatch import TurnDispatcher
from mindroom.turns.ingress import TurnIngress
from mindroom.usage.storage import run_usage_snapshot
from tests.bot_helpers import make_test_agent_bot
from tests.fakes.scripted_model import SYNTHETIC, Await, ScriptedModel, answer, calls, tool_call, usage
from tests.identity_helpers import persist_entity_accounts
from tests.journal_helpers import admit_dispatch_event
from tests.response_runner_helpers import _envelope, _plain_request, _target
from tests.runtime_fixture_helpers import make_matrix_client_mock
from tests.scripted_agent_helpers import registered_toolkit
from tests.streaming_metadata_helpers import ai_run
from tests.support.approvals import handle_card_response_for_test
from tests.support.common import SETTLE_TIMEOUT_SECONDS, TEST_PASSWORD
from tests.support.delivery import parsed_route
from tests.support.turn_deps import install_runtime_journal_support, unwrap_extracted_collaborator
from tests.support.turn_inputs import drain_coalescing, make_ingress_facts, message_origin
from tests.support.turn_mocks import install_model_providers, make_visible_message
from tests.test_media_delivery import image_bytes
from tests.test_reply_endings_characterization import (
    _REQUESTER,
    _ROOM,
    _SOURCE,
    _dispatch_room_message,
    _new_bot,
    _require_echo_approval,
    _respond_auto_approved,
    _streams_then_blocks,
    _team_reply,
    _team_scope,
    _trace_events,
    _Turn,
    _turn,
    _wait_shown,
)
from tests.test_response_redaction_recovery import _redaction
from tests.turn_dispatch_helpers import dispatch_test_turn

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence

    from mindroom.coalescing.batch import CoalescingKey, PreparedTurn
    from mindroom.event_journal.goals import Goal
    from mindroom.history.types import HistoryScope
    from mindroom.hooks.context import AfterResponseContext
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelRequest
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.thread_history_result import ThreadHistoryResult
    from mindroom.message_target import MessageTarget
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.response_lifecycle import QueuedHumanNoticeReservation
    from mindroom.response_sources import SourceFate
    from mindroom.turn_store import SourcePreparation
    from mindroom.turns.dispatch import _PreparedTextDispatch
    from mindroom.turns.facts import IngressFacts
    from tests.fakes.scripted_model import ScriptStep

pytestmark = pytest.mark.asyncio

_TOOL = "steer_flow_echo"
_AGENT_ID = "@mindroom_general:localhost"
_STEER = "$steer"
_STEER_TEXT = "Also print the date"
_BRIDGE_REQUESTER = "@bridge_123:localhost"
_RELAY_SENDER = "@mindroom_writer:localhost"
_RESEARCH_ID = "@mindroom_research:localhost"
_RELAY_EVENT = "$relay"
_FIRST_BATCH = calls(tool_call("echo", "call-1", text="hi"), content="Looking. ")
_THINKING = "Checking the result."
# The judge's question is whether the reply should stop for the queue.
_WAIT = '{"decision": false}'
_CANNOT_WAIT = '{"decision": true}'
_APPROVAL_WAIT = "Waiting for approval: `echo`"
# What a resume that ends with no text of its own shows, so its approval finishes through its acknowledged FINAL.
_APPROVAL_FALLBACK = "Tool approval continuation completed"


def _first_batch_during(step: Callable[[], Awaitable[None]]) -> list[ScriptStep]:
    return [*_FIRST_BATCH[:-1], Await(step), _FIRST_BATCH[-1]]


class _Tools(Toolkit):
    """One quick tool; ``during`` runs while it does, as a person's message can arrive while a tool runs."""

    during: ClassVar[Callable[[], None] | None] = None

    def __init__(self) -> None:
        super().__init__(name="echo", tools=[self.echo])

    async def echo(self, text: str) -> str:
        """Echo the text back.

        Args:
            text: What to echo.

        """
        if type(self).during is not None:
            type(self).during()
        return f"echoed {text}"


@pytest.fixture
def tools() -> Iterator[type[_Tools]]:
    """Register the echo toolkit for one test."""
    _Tools.during = None
    with registered_toolkit(_TOOL, _Tools):
        yield _Tools


async def _flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    scripts: Mapping[str, Sequence[Sequence[ScriptStep]]],
    show_tool_calls: bool = True,
    judge: bool = False,
    streaming: bool = True,
) -> _Turn:
    """Build the bot, its agent answering in the room, with a mid-turn judge playing the ``judge`` script if asked."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        show_tool_calls=show_tool_calls,
        tools=[_TOOL],
        scripts=scripts,
    )
    agent = turn.bot.config.agents["general"]
    agent.thread_mode = "room"
    if judge:
        turn.bot.config.models["judge"] = ModelConfig(provider="openai", id="judge")
        turn.bot.config.judgments["judge"] = LLMJudgmentConfig(provider="llm", model="judge")
        agent.mid_turn = MidTurnConfig(judgment="judge")
    return turn


def _queued_facts(turn: _Turn, sender: str) -> IngressFacts:
    if sender == _RELAY_SENDER:
        return make_ingress_facts(
            sender,
            requester_user_id=_REQUESTER,
            source_kind=TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            original_sender=_REQUESTER,
            original_sender_is_human=True,
            sender_entity_name="writer",
        )
    requester = turn.bot.config.authorization.resolve_alias(sender)
    return replace(make_ingress_facts(sender, requester_user_id=requester), physical_sender_is_human=True)


def _arrival(
    turn: _Turn,
    *,
    mode: MidTurnMode,
    sender: str = _REQUESTER,
    thread_id: str | None = None,
    event_id: str = _STEER,
) -> tuple[list[QueuedHumanNoticeReservation], Callable[[], None]]:
    """Return a callback that reserves a message once, as its ingress does, and its reservations."""
    notices: list[QueuedHumanNoticeReservation] = []

    def arrive() -> None:
        if notices:
            return
        target = _target(thread_id=thread_id, reply_to_event_id=event_id)
        envelope = replace(
            _envelope(target, source_event_id=event_id),
            body=_STEER_TEXT,
            origin=_queued_facts(turn, sender).origin,
        )
        notice = turn.runner.lifecycle_coordinator.reserve_waiting_human_message(
            target=target,
            response_envelope=envelope,
            mode=mode,
        )
        assert notice is not None
        notices.append(notice)

    return notices, arrive


def _queue_while_tool_runs(
    turn: _Turn,
    tools: type[_Tools],
    *,
    mode: MidTurnMode,
) -> list[QueuedHumanNoticeReservation]:
    """Reserve the requester's ``$steer`` while the reply's tool runs; return its reservations."""
    notices, tools.during = _arrival(turn, mode=mode)
    return notices


def _first_request(*, thread_id: str | None = None) -> ResponseRequest:
    """Return the request for ``$event``, with the full room history a judge reads before it: none."""
    history = thread_history_result(
        [make_visible_message(sender=_REQUESTER, body="hello", event_id=_SOURCE)],
        is_full_history=True,
    )
    return replace(_plain_request(_target(thread_id=thread_id)), thread_history=history)


async def _respond_person_approved(
    turn: _Turn,
    request: ResponseRequest,
    *,
    during_pause: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """Answer ``request``, whose ``echo`` call waits for a person: the requester approves its card and the reply resumes.

    The pause shows its waiting text, unlike one a policy grants at once. The approved source then runs again, as its
    woken source does, and the resume runs inside that response.
    """
    _require_echo_approval(turn)
    try:
        await turn.runner.generate_response(request)
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
        assert (await _reply(turn, _SOURCE)).state is rl.ReplyState.PAUSED
        assert (turn.homeserver.bodies[-1], turn.homeserver.statuses[-1]) == (_APPROVAL_WAIT, "approval_pending")
        if during_pause is not None:
            await during_pause()
        approved = await handle_card_response_for_test(
            approval_manager.get_approval_store(),
            room_id=_ROOM,
            sender_id=_REQUESTER,
            card_event_id="$approval-card",
            status="approved",
            authorize_responder=lambda _entity_name: True,
        )
        assert approved.consumed
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
        await turn.runner.generate_response(request)
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
    finally:
        await shutdown_approval_runtime()


def _room(sender: str = _REQUESTER) -> nio.MatrixRoom:
    room = nio.MatrixRoom(_ROOM, _AGENT_ID)
    room.add_member(_REQUESTER, "User", None)
    room.add_member(_AGENT_ID, "General", None)
    if sender != _REQUESTER:
        room.add_member(sender, sender, None)
    return room


def _research_room(turn: _Turn, *, joined: bool = True) -> nio.MatrixRoom:
    turn.bot.config.agents["research"] = AgentConfig(display_name="Research", rooms=[_ROOM])
    persist_entity_accounts(turn.bot.config, turn.bot.runtime_paths)
    room = _room(_RESEARCH_ID) if joined else _room()
    room.members_synced = True
    return room


async def _admit(turn: _Turn, event_id: str = _STEER, *, sender: str = _REQUESTER) -> None:
    """Admit the message to the journal, as its ingress does."""
    await turn.bot.journal_principal().admit(
        InboundEvent(
            event_id=event_id,
            room_id=_ROOM,
            thread_id=None,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=sender,
            origin_server_ts=2,
            source={},
        ),
    )


async def _dispatch(
    turn: _Turn,
    notice: QueuedHumanNoticeReservation | None,
    *,
    mode: MidTurnMode = MidTurnMode.STEER,
    event_id: str = _STEER,
    body: str = _STEER_TEXT,
    sender: str = _REQUESTER,
) -> None:
    """Hand the requester's message to the turn dispatcher, as the gate does once the reply ends; wait for its reply."""
    await _admit(turn, event_id, sender=sender)
    content: dict[str, object] = {"msgtype": "m.text", "body": body, MID_TURN_MODE_KEY: mode.value}
    if sender == _RELAY_SENDER:
        content |= {
            ORIGINAL_SENDER_KEY: _REQUESTER,
            SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            "m.mentions": {"user_ids": [_AGENT_ID]},
        }
    event = PreparedIngress(
        sender=sender,
        event_id=event_id,
        body=body,
        source={"type": "m.room.message", "event_id": event_id, "sender": sender, "content": content},
        server_timestamp=2,
    )
    await dispatch_test_turn(
        turn.bot._turn_dispatcher,
        _room(sender),
        event,
        facts=_queued_facts(turn, sender),
        queued_notice_reservation=notice,
    )
    await turn.runner.inbox.drain_inbox_responses()


def _wire(messages: Sequence[Message]) -> list[tuple[object, ...]]:
    """Return what a provider body carries of each message: role, content, calls and the call a result answers."""
    return [(m.role, m.content, m.tool_calls, m.tool_call_id) for m in messages]


def _last_edit(turn: _Turn, event_id: str) -> dict[str, Any]:
    """Return the last write that edits the reply event ``event_id``."""
    return [c for c in turn.homeserver.writes if c.get("m.relates_to", {}).get("event_id") == event_id][-1]


def _completed_run_metadata(final: dict[str, Any]) -> dict[str, Any]:
    assert final[STREAM_STATUS_KEY] == "completed"
    run_metadata = ai_run(final)
    assert run_metadata is not None
    assert run_metadata["status"] == "completed"
    return run_metadata


def _assert_steered(final: dict[str, Any], *, show_reasoning: bool = False) -> None:
    """A steered reply remains completed, including in its Matrix replacement content."""
    run_metadata = _completed_run_metadata(final)
    assert run_metadata["ended_for"] == "steer"
    assert run_metadata["model"]
    if show_reasoning:
        reasoning = visible_content_from_content(final)[REASONING_CONTENT_KEY]
        assert isinstance(reasoning, dict)
        assert reasoning["text"] == _THINKING


def _answered_sources(turn: _Turn) -> list[str]:
    """Return the message each new reply event answers, in the order the replies were sent."""
    relations = [content.get("m.relates_to", {}) for content in turn.homeserver.writes]
    return [
        relation["io.mindroom.in_reply_to"]["event_id"]
        for relation in relations
        if "io.mindroom.in_reply_to" in relation
    ]


async def _assert_settled(turn: _Turn, source_event_id: str) -> None:
    """Assert the source's own turn completed, the journal holds it settled, and nobody still claims it."""
    record = await turn.bot._turn_store.get_turn_record(source_event_id)
    assert record is not None
    assert record.source_event_ids == (source_event_id,)
    assert record.completed
    assert not await turn.bot.journal_principal().is_pending(source_event_id)
    assert not turn.bot._turn_store.has_live_turn_claim(source_event_id)


async def _reply(turn: _Turn, source_event_id: str) -> rl.Reply:
    reply = await turn.bot.journal_principal().replies.for_sources((source_event_id,))
    assert reply is not None
    return reply


def _contents(request: ModelRequest) -> list[str]:
    return [str(message.content) for message in request.messages]


def _serve_photo(turn: _Turn) -> None:
    """Serve the synthetic photo without a homeserver."""
    turn.bot.client.download = AsyncMock(
        return_value=nio.DownloadResponse(body=image_bytes(), content_type="image/png", filename="photo.png"),
    )


def _current_images(request: ModelRequest) -> list[bytes | None]:
    return [
        Path(image.filepath).read_bytes() if image.filepath is not None else image.content
        for message in request.messages
        if not message.from_history
        for image in message.images or ()
    ]


@pytest.mark.parametrize("sender", [_REQUESTER, "@other:localhost"], ids=["requester", "bystander"])
@pytest.mark.usefixtures("tools")
async def test_keyless_message_during_a_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sender: str,
) -> None:
    """A keyless message steers only its writer's reply; unjudged small talk never gets a waiting badge."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": []}, judge=True)
    room = _room()
    if sender != _REQUESTER:
        room.add_member(sender, "Other", None)
    turn.bot.client.rooms[_ROOM] = room
    requester_sent = sender == _REQUESTER

    async def arrive() -> None:
        body = _STEER_TEXT if requester_sent else "Lunch, anyone?"
        await _dispatch_room_message(turn, _STEER, 2, {"msgtype": "m.text", "body": body}, sender=sender)
        queue = turn.runner.lifecycle_coordinator._conversation_for(_target())
        [pending] = queue.pending_message_snapshot()
        assert pending.event_id == _STEER
        assert pending.requester_id == sender
        if not requester_sent:
            assert queue.pending_mid_turn_snapshot() == ()

    model = turn.models["default"]
    model.turns.extend([_first_batch_during(arrive), answer("Finished."), answer("Next.")])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request())
        old_reply = await _reply(turn, _SOURCE)
        final = _last_edit(turn, old_reply.event_id)
        assert _completed_run_metadata(final).get("ended_for") == ("steer" if requester_sent else None)
        await drain_coalescing(turn.bot)

    if requester_sent:
        assert _answered_sources(turn) == [_SOURCE, _STEER]
        assert len(model.requests) == 2
        assert any(_STEER_CONTINUATION_LINE in text for text in _contents(model.requests[-1]))
        await _assert_settled(turn, _STEER)
    else:
        assert QUEUED_MESSAGE_NOTICE_TEXT not in _contents(model.requests[1])


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize("ordering", ["late-route", "early-route", "late-original"])
async def test_duplicate_route_or_original_does_not_stop_its_own_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ordering: str,
) -> None:
    """A route and its original can both arrive, but must not stop the one reply that answers them."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": [], "judge": [answer(_WAIT)]}, judge=True)
    steward, thread = "@mindroom_writer:localhost", "$thread"
    room = _room(steward)
    room.members_synced = True
    turn.bot.client.rooms[_ROOM] = room
    turn.bot.config.agents["general"].thread_mode = "thread"
    turn.bot.config.agents["writer"].rooms = [_ROOM]
    threaded = {"msgtype": "m.text", "m.relates_to": {"rel_type": "m.thread", "event_id": thread}}
    request = _first_request(thread_id=thread)
    history = thread_history_result(
        [
            make_visible_message(sender=_REQUESTER, body="Start here", event_id=thread),
            *request.thread_history,
            make_visible_message(sender=_AGENT_ID, body="First reply", thread_id=thread),
            make_visible_message(sender=_REQUESTER, body=_STEER_TEXT, event_id=_STEER, thread_id=thread),
        ],
        is_full_history=True,
    )
    monkeypatch.setattr(ConversationResolver, "fetch_thread_history", AsyncMock(return_value=history))
    monkeypatch.setattr(ConversationResolver, "_dispatch_thread_snapshot", AsyncMock(return_value=history))
    pending_before_lock: list[str] = []
    pending_during_reply: list[tuple[int, int, int]] = []

    async def original() -> None:
        await _dispatch_room_message(turn, _STEER, 2, threaded | {"body": _STEER_TEXT})

    async def route() -> None:
        await admit_dispatch_event(
            turn.bot._journal_dispatcher,
            room,
            parsed_route(
                {
                    "body": _STEER_TEXT,
                    ROUTE_EVENT_TYPE: {"entity": _AGENT_ID, "event_ids": [_STEER], "thread_id": thread},
                    ORIGINAL_SENDER_KEY: _REQUESTER,
                    SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                    MID_TURN_MODE_KEY: "steer",
                },
                sender=steward,
                origin_server_ts=3,
            ),
            EventKind.ROUTE,
            EventClass.ACTIONABLE,
        )
        await turn.bot._journal_dispatcher.drain_once()

    async def while_first_replies() -> None:
        await original()
        if ordering == "early-route":
            await route()
            queue = turn.runner.lifecycle_coordinator._conversation_for(request.response_envelope.target)
            pending_before_lock.extend(message.event_id for message in queue.pending_message_snapshot())

    async def while_follow_up_replies() -> None:
        if ordering == "late-route":
            await route()
        elif ordering == "late-original":
            await original()
        queue = turn.runner.lifecycle_coordinator._conversation_for(request.response_envelope.target)
        pending_during_reply.append(
            (queue.pending_human_messages, len(queue.interrupting_snapshot()), len(queue.pending_mid_turn_snapshot())),
        )

    delivered = "Here is the follow-up answer."
    model = turn.models["default"]
    model.turns.append([Await(while_follow_up_replies), *answer(delivered)])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        if ordering == "late-original":
            await route()
        else:
            model.turns.insert(0, _first_batch_during(while_first_replies))
            await turn.runner.generate_response(request)
        await drain_coalescing(turn.bot)

    owner = "$route" if ordering == "late-original" else _STEER
    assert (await _reply(turn, owner)).state is rl.ReplyState.COMPLETED
    assert [
        body
        for body, status in zip(turn.homeserver.bodies, turn.homeserver.statuses, strict=True)
        if body == delivered and status == "completed"
    ] == [delivered]
    assert (len(model.requests), len(turn.models["judge"].requests)) == (1 if ordering == "late-original" else 2, 0)
    assert pending_during_reply == [(0, 0, 0)]
    if ordering == "early-route":
        assert pending_before_lock == [_STEER, "$route"]


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize(
    ("case", "steers"),
    [
        ("team-owned-by-other", False),
        ("self-mention", True),
        ("image", False),
        ("captioned-image", True),
        ("closed-image", True),
        ("closed-captioned-image", True),
        ("edit", False),
    ],
)
async def test_steer_requires_the_running_responder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    *,
    steers: bool,
) -> None:
    """Use real waiting notices and let the current tool batch finish before checking how the reply ended."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": [], "judge": [answer(_WAIT)]}, judge=True)
    room = _room()
    # The team owner is chosen by sorted Matrix ID, not the order of the mentions.
    other_name = "alpha" if case == "team-owned-by-other" else "research"
    other = f"@mindroom_{other_name}:localhost"
    turn.bot.config.agents[other_name] = AgentConfig(display_name="Other", rooms=[_ROOM])
    persist_entity_accounts(turn.bot.config, turn.bot.runtime_paths)
    if case != "image":
        room.add_member(other, "Research", None)
    room.members_synced = True
    turn.bot.client.rooms[_ROOM] = room
    _serve_photo(turn)

    async def arrive() -> None:
        content: dict[str, object] = {"msgtype": "m.text", "body": _STEER_TEXT}
        if case in {"edit", "self-mention"}:
            content["m.mentions"] = {"user_ids": [_AGENT_ID]}
        if case == "team-owned-by-other":
            content["m.mentions"] = {"user_ids": [_AGENT_ID, other]}
        if case in {"image", "closed-image", "closed-captioned-image"}:
            image: dict[str, object] = {
                "msgtype": "m.image",
                "body": "Check the picture" if case == "closed-captioned-image" else "photo.png",
                "filename": "photo.png",
                "url": "mxc://localhost/photo",
            }
            if case != "image":
                image[SUBMISSION_CONTENT_KEY] = {"id": "completed", "more": False}
            await _dispatch_room_message(
                turn,
                "$image",
                2,
                image,
                kind=EventKind.MEDIA,
            )
            # Only the unmarked upload can be the legacy companion of this text.
            room.add_member(other, "Research", None)
            content["m.mentions"] = {"user_ids": [other]}
        if case == "captioned-image":
            content |= {"msgtype": "m.image", "filename": "photo.png", "url": "mxc://localhost/photo"}
            await _dispatch_room_message(turn, _STEER, 3, content, kind=EventKind.MEDIA)
            return
        await _dispatch_room_message(turn, _STEER, 3, content)
        if case == "edit":
            await _dispatch_room_message(
                turn,
                "$edit",
                4,
                {
                    "msgtype": "m.text",
                    "body": "* research, " + _STEER_TEXT,
                    "m.new_content": content | {"m.mentions": {"user_ids": [other]}},
                    "m.relates_to": {"rel_type": "m.replace", "event_id": _STEER},
                },
            )

    model = turn.models["default"]
    model.turns.extend([_first_batch_during(arrive), answer("Done."), answer("Next.")])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request())
        old_reply = await _reply(turn, _SOURCE)
        final = _last_edit(turn, old_reply.event_id)
        await drain_coalescing(turn.bot)

    assert _completed_run_metadata(final).get("ended_for") == ("steer" if steers else None)
    if case in {"closed-image", "closed-captioned-image"}:
        assert not await turn.bot.journal_principal().is_pending("$image")


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize("mode", [None, MidTurnMode.STEER, MidTurnMode.QUEUE, MidTurnMode.AUTO])
async def test_bare_zip_uses_its_sent_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: MidTurnMode | None,
) -> None:
    """A file with no caption can interrupt directly, wait, or take Auto's unjudgeable path."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": [], "judge": []}, judge=True)
    turn.bot.client.rooms[_ROOM] = _room()
    archive = nio.DownloadResponse(body=b"PK synthetic archive", content_type="application/zip", filename="a.zip")
    turn.bot.client.download = AsyncMock(return_value=archive)

    snapshots = []

    async def arrive() -> None:
        content: dict[str, object] = {
            "msgtype": "m.file",
            "body": "a.zip",
            "url": "mxc://localhost/archive",
            SUBMISSION_CONTENT_KEY: {"id": "zip", "more": False},
        }
        if mode is not None:
            content[MID_TURN_MODE_KEY] = mode.value
        await _dispatch_room_message(turn, _STEER, 2, content, kind=EventKind.MEDIA)
        queue = turn.runner.lifecycle_coordinator._conversation_for(_target())
        snapshots.append([(pending.mode, pending.text) for pending in queue.pending_message_snapshot()])

    model = turn.models["default"]
    model.turns.extend([_first_batch_during(arrive), answer("Finished."), answer("Next.")])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request())
        await drain_coalescing(turn.bot)
    assert snapshots == [[(mode or MidTurnMode.STEER, None)]]
    final = _last_edit(turn, (await _reply(turn, _SOURCE)).event_id)
    assert _completed_run_metadata(final).get("ended_for") == ("steer" if mode in {None, MidTurnMode.STEER} else None)
    assert not turn.models["judge"].requests
    assert len(model.requests) == (2 if mode in {None, MidTurnMode.STEER} else 3)
    await _assert_settled(turn, _STEER)


def _approval_wait_reactions(turn: _Turn, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    reactions = AsyncMock()
    monkeypatch.setattr(type(turn.runner.lifecycle_coordinator), "approval_holds", lambda *_args: ("$approval",))
    monkeypatch.setattr(
        type(unwrap_extracted_collaborator(turn.bot._delivery_gateway)),
        "send_judgment_reaction",
        reactions,
    )
    return reactions


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize(
    ("first_kind", "recipient", "last_arrives"),
    [
        ("m.image", "other", "during reply"),
        ("m.audio", "self", "during reply"),
        ("m.image", "self", "after reply"),
        ("transcript", "other", "during reply"),
        ("transcript", "self", "during reply"),
        ("transcript", "inherited", "during reply"),
        ("transcript", "inherited", "after reply"),
        ("transcript", "off-room", "during reply"),
        ("transcript", "off-room-queue", "during reply"),
        ("transcript", "filename", "during reply"),
    ],
)
async def test_marked_media_waits_for_its_final_part_address(  # noqa: C901, PLR0915 - exercise both sides of the same readiness boundary
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_kind: str,
    recipient: str,
    last_arrives: str,
) -> None:
    """One send is one message: its first part neither steers nor is answered before the last part gives the address."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": [], "judge": []}, judge=True)
    other = _RESEARCH_ID
    off_room = recipient.startswith("off-room")
    turn.bot.client.rooms[_ROOM] = _research_room(turn, joined=not off_room)
    transcribed = first_kind == "transcript"
    filename = recipient == "filename"
    addressed_to_self = recipient in {"self", "filename"}
    turn.bot.config.voice.enabled = transcribed
    release_voice = asyncio.Event()
    premature_notices = []
    premature_reaction = False
    reactions = _approval_wait_reactions(turn, monkeypatch)
    mention_sources = []
    original_dispatch = TurnDispatcher.dispatch_turn

    async def dispatch(dispatcher: TurnDispatcher, batch: PreparedTurn) -> bool:
        if _STEER in batch.handled_turn.source_event_ids:
            mention_sources.extend(batch.payload.mention_sources or ())
        return await original_dispatch(dispatcher, batch)

    monkeypatch.setattr(TurnDispatcher, "dispatch_turn", dispatch)
    if transcribed:
        address = "@general" if off_room or recipient in {"other", "filename"} else "@research"

        async def transcribe(*_args: object, **_kwargs: object) -> str:
            await release_voice.wait()
            return f"{address} listen"

        monkeypatch.setattr("mindroom.voice.handler._handle_voice_message", transcribe)
    _serve_photo(turn)
    first_id = "$first-part"
    gate = turn.bot._coalescing_gate

    async def wait_for_lane(event_id: str) -> None:
        while gate.lanes.has_pending_source_event(event_id):  # noqa: ASYNC110 - wait for real lane handoff
            await asyncio.sleep(0.001)

    async def send_last() -> None:
        media = filename or not transcribed
        last = {
            "msgtype": "m.file" if filename else "m.image" if media else "m.text",
            "body": "Use the recording" if transcribed else "photo.png",
            "m.mentions": {"user_ids": [_AGENT_ID if recipient == "self" else other]},
            MID_TURN_MODE_KEY: "queue" if recipient == "off-room-queue" else "steer",
            SUBMISSION_CONTENT_KEY: {"id": "multipart", "more": False},
        }
        if off_room or recipient in {"inherited", "filename"}:
            last.pop("m.mentions")
        if off_room:
            last["body"] = "@research Use the recording"
        if filename:
            last["body"] = "@research meeting notes.pdf"
        if media:
            last["url"] = "mxc://localhost/photo"
        await _dispatch_room_message(turn, _STEER, 3, last, kind=EventKind.MEDIA if media else EventKind.MESSAGE)

    async def arrive() -> None:
        nonlocal premature_reaction
        first = {
            "msgtype": "m.audio" if transcribed else first_kind,
            "body": "part.png" if first_kind == "m.image" else "part.ogg",
            "url": "mxc://localhost/part",
            MID_TURN_MODE_KEY: "steer",
            SUBMISSION_CONTENT_KEY: {"id": "multipart", "more": True},
        }
        await _dispatch_room_message(turn, first_id, 2, first, kind=EventKind.MEDIA)
        if transcribed:
            if last_arrives == "during reply":
                await send_last()
                premature_notices.extend(
                    turn.runner.lifecycle_coordinator._conversation_for(_target()).interrupting_snapshot(),
                )
                await asyncio.sleep(0)  # Run any reaction published by premature ingress.
                premature_reaction = reactions.called
                release_voice.set()
                await wait_for_lane(_STEER)
            return
        # Wait for actual gate ownership, not just the voice callback's deferred journal handoff.
        await wait_for_lane(first_id)
        assert gate.has_pending_source_event(first_id)
        assert not turn.runner.lifecycle_coordinator._conversation_for(_target()).interrupting_snapshot()
        if last_arrives == "during reply":
            await send_last()

    model = turn.models["default"]
    model.turns.extend([_first_batch_during(arrive), answer("Finished."), answer("Next.")])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request())
        if last_arrives == "after reply":
            # The reply ended on its own; the idle conversation must not answer the first part alone.
            await asyncio.sleep(0.05)
            assert len(model.requests) == 2
            assert gate.has_pending_source_event(first_id)
            await send_last()
            release_voice.set()
            await wait_for_lane(_STEER)
        await drain_coalescing(turn.bot)
    assert not premature_notices
    assert not premature_reaction
    assert reactions.call_count == int(addressed_to_self or recipient == "off-room-queue")
    steers = addressed_to_self and last_arrives == "during reply"
    final = _last_edit(turn, (await _reply(turn, _SOURCE)).event_id)
    assert _completed_run_metadata(final).get("ended_for") == ("steer" if steers else None)
    # Off-room mentions keep ordinary reply eligibility but cannot stop the running reply.
    assert len(model.requests) == (2 if steers or recipient in {"other", "inherited"} else 3)
    assert not turn.models["judge"].requests
    if off_room:
        assert [source["body"] for source in mention_sources] == ["@research Use the recording"]
    if filename:
        assert [source["body"] for source in mention_sources] == [f"{_AGENT_ID} listen"]
    for event_id in (first_id, _STEER):
        assert not await turn.bot.journal_principal().is_pending(event_id)
    if addressed_to_self:
        record = await turn.bot._turn_store.get_turn_record(_STEER)
        assert record is not None
        assert record.source_event_ids == (first_id, _STEER)


@pytest.mark.usefixtures("tools")
async def test_editing_marked_opener_keeps_final_voice_judgment_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An edit to the first part updates the existing notice without replacing the final transcript with a filename."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": [], "judge": [answer(_WAIT)]}, judge=True)
    turn.bot.client.rooms[_ROOM] = _room()
    turn.bot.config.voice.enabled = True
    _serve_photo(turn)
    monkeypatch.setattr("mindroom.voice.handler._handle_voice_message", AsyncMock(return_value="Use blue instead"))
    snapshots = []

    async def arrive() -> None:
        opener = {"msgtype": "m.text", "body": "An update", SUBMISSION_CONTENT_KEY: {"id": "send", "more": True}}
        await _dispatch_room_message(turn, "$opener", 2, opener)
        voice = {
            "msgtype": "m.audio",
            "body": "recording.ogg",
            "url": "mxc://localhost/audio",
            MID_TURN_MODE_KEY: "auto",
            SUBMISSION_CONTENT_KEY: {"id": "send", "more": False},
        }
        await _dispatch_room_message(turn, _STEER, 3, voice, kind=EventKind.MEDIA)
        while turn.bot._coalescing_gate.lanes.has_pending_source_event(_STEER):  # noqa: ASYNC110
            await asyncio.sleep(0.001)
        queue = turn.runner.lifecycle_coordinator._conversation_for(_target())
        snapshots.append([item.text for item in queue.pending_message_snapshot()])
        changed = opener | {"body": "A corrected update", "m.mentions": {"user_ids": [_AGENT_ID]}}
        await _dispatch_room_message(
            turn,
            "$edit-opener",
            4,
            changed | {"m.new_content": changed, "m.relates_to": {"rel_type": "m.replace", "event_id": "$opener"}},
        )
        snapshots.append([item.text for item in queue.pending_message_snapshot()])

    turn.models["default"].turns.extend(
        [_first_batch_during(arrive), answer("Finished."), answer("Next.")],
    )
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request())
        await drain_coalescing(turn.bot)
    assert snapshots == [["Use blue instead"], ["Use blue instead"]]


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize("split", [None, "opener", "closer"])
async def test_marked_goal_reserves_only_its_eligible_waiting_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    split: str | None,
) -> None:
    """A standalone goal honors its own address even when an edit splits it off from a send."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": []})
    turn.bot.client.rooms[_ROOM] = _room("@other:localhost")
    marks = {"id": "multipart", "more": False}
    closer = {"msgtype": "m.text", "body": "/goal status", MID_TURN_MODE_KEY: "queue", SUBMISSION_CONTENT_KEY: marks}
    snapshots = []
    reactions = _approval_wait_reactions(turn, monkeypatch)
    goals = []
    original_dispatch = TurnDispatcher.dispatch_turn

    async def dispatch(dispatcher: TurnDispatcher, batch: PreparedTurn) -> bool:
        if batch.command is not None or batch.handled_turn.disposition_for() is SourceDisposition.GOAL:
            goals.append(batch.handled_turn.source_event_ids)
        return await original_dispatch(dispatcher, batch)

    monkeypatch.setattr(TurnDispatcher, "dispatch_turn", dispatch)

    async def arrive() -> None:
        queue = turn.runner.lifecycle_coordinator._conversation_for(_target())
        opener_id = "$opener"
        other = {"m.mentions": {"user_ids": ["@other:localhost"]}}
        if split is not None:
            opening = closer | {"body": "initial", SUBMISSION_CONTENT_KEY: marks | {"more": True}}
            await _dispatch_room_message(turn, opener_id, 2, opening | (other if split == "opener" else {}))
        await _dispatch_room_message(turn, _STEER, 3, closer if split is None else closer | {"body": "follow-up"})
        snapshots.append([item.event_id for item in queue.pending_message_snapshot()])
        if split is not None:
            edited_id = opener_id if split == "opener" else _STEER
            changed = closer | other | {"body": "/goal"}
            await _dispatch_room_message(
                turn,
                "$goal-edit",
                4,
                changed | {"m.new_content": changed, "m.relates_to": {"rel_type": "m.replace", "event_id": edited_id}},
            )
            snapshots.append([item.event_id for item in queue.pending_message_snapshot()])

    turn.models["default"].turns.extend(
        [_first_batch_during(arrive), answer("Finished."), answer("Next.")],
    )
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request())
        await drain_coalescing(turn.bot)
    expected = {None: [[_STEER]], "closer": [[_STEER], []], "opener": [[], [_STEER]]}
    assert snapshots == expected[split]
    assert [call.kwargs["event_id"] for call in reactions.await_args_list] == [_STEER]
    assert goals == [("$opener" if split == "opener" else _STEER,)]
    await _assert_settled(turn, _STEER)


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize(
    "text_position",
    ["before", "between", "after", "between-other", "between-transcript", "after-late-close", "before-legacy"],
)
async def test_queued_media_send_batches_with_compatible_text_in_receipt_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text_position: str,
) -> None:
    """Independent text cannot split the media send and joins its turn only if it addresses the same agent."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": []})
    other = "@mindroom_research:localhost"
    transcribed = text_position == "between-transcript"
    if text_position == "after-late-close":
        # The receipt times differ, so the bound has passed by the close; the reply still holds both events.
        monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", 0.0)
    with_other = transcribed or text_position == "between-other"
    turn.bot.client.rooms[_ROOM] = _research_room(turn) if with_other else _room()
    turn.bot.config.voice.enabled = transcribed
    if transcribed:
        monkeypatch.setattr("mindroom.voice.handler._handle_voice_message", AsyncMock(return_value="@research listen"))
    _serve_photo(turn)
    upload, caption, text = "$upload", "$caption", "$independent"
    ordered = [upload, caption]
    ordered.insert({"before": 0, "before-legacy": 0, "after": 2, "after-late-close": 2}.get(text_position, 1), text)

    async def arrive() -> None:
        for timestamp, event_id in enumerate(ordered, start=2):
            content: dict[str, object] = {MID_TURN_MODE_KEY: "queue"}
            if event_id != text:
                content[SUBMISSION_CONTENT_KEY] = {"id": "photo-send", "more": event_id == upload}
            if event_id == upload or (event_id == text and text_position == "before-legacy"):
                content.update(
                    msgtype="m.audio" if transcribed else "m.image",
                    body="part.ogg" if transcribed else "photo.png",
                    url="mxc://localhost/part",
                )
                await _dispatch_room_message(turn, event_id, timestamp, content, kind=EventKind.MEDIA)
            else:
                content.update(msgtype="m.text", body="Look at this" if event_id == caption else "Focus on color")
                if with_other:
                    address = other if text_position == "between-other" and event_id == text else _AGENT_ID
                    content["m.mentions"] = {"user_ids": [address]}
                await _dispatch_room_message(turn, event_id, timestamp, content)

    model = turn.models["default"]
    model.turns.extend([_first_batch_during(arrive), answer("Finished."), answer("Next.")])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request())
        await drain_coalescing(turn.bot)

    expected = (upload, caption) if text_position == "between-other" else tuple(ordered)
    record = await turn.bot._turn_store.get_turn_record(expected[-1])
    assert record is not None
    assert record.completed
    assert record.source_event_ids == expected
    transcript_echo = [upload] if transcribed else []
    assert _answered_sources(turn) == [_SOURCE, *transcript_echo, expected[-1]]
    assert len(model.requests) == 3
    if not transcribed:
        assert _current_images(model.requests[-1]) == [image_bytes()] * (2 if text_position == "before-legacy" else 1)
    assert not await turn.bot.journal_principal().is_pending(text)


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize(
    "arrival",
    ["busy-upload-first", "busy-text-first", "idle", "idle-adaptive", "idle-marked", "idle-upload"],
)
async def test_missing_submission_close_preserves_waiting_turns(  # noqa: C901, PLR0915 - exercise live and queued expiry paths
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arrival: str,
) -> None:
    """Expiry batches compatible text, while an open send cannot hold or supersede earlier text."""
    idle = arrival.startswith("idle")
    adaptive = arrival == "idle-adaptive"
    upload_first = arrival != "busy-text-first"
    second_upload = arrival == "idle-upload"
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": []})
    turn.bot.config.agents["general"].thread_mode = "thread"
    bob, thread = "@bob:localhost", "$thread"
    room = _room(bob if adaptive else _REQUESTER)
    room.members_synced = True
    turn.bot.client.rooms[_ROOM] = room
    if upload_first:
        # For busy backlog, the text arrives after the opener's wait but before idle.
        monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", 0.4 if idle else 0.0)
    _serve_photo(turn)
    upload, text = "$upload", "$independent"
    visible = [make_visible_message(sender=_AGENT_ID, body="Earlier reply", thread_id=thread)]
    if adaptive:
        turn.bot.config.agents["general"].participation = ParticipationConfig(debounce_seconds=5, judgment="disabled")
        visible.insert(0, make_visible_message(event_id=thread, sender=bob, body="Help me with a photo"))
    gate = turn.bot._coalescing_gate
    admissions = Mock(wraps=gate.submit_lane_slot)
    monkeypatch.setattr(gate, "submit_lane_slot", admissions)

    async def read_history(*_args: object, **_kwargs: object) -> ThreadHistoryResult:
        return thread_history_result(visible, is_full_history=True)

    monkeypatch.setattr(ConversationResolver, "fetch_thread_history", read_history)
    monkeypatch.setattr(ConversationResolver, "_dispatch_thread_snapshot", read_history)
    common = {
        MID_TURN_MODE_KEY: "queue",
        "m.relates_to": {"rel_type": "m.thread", "event_id": thread},
        **({} if idle else {"m.mentions": {"user_ids": [_AGENT_ID]}}),
    }
    photo = {"msgtype": "m.image", "body": "photo.png", "url": "mxc://localhost/photo", **common}
    extra = {"msgtype": "m.text", "body": "Focus on color", **common}
    if arrival == "idle-marked":
        extra[SUBMISSION_CONTENT_KEY] = {"id": "separate", "more": False}
    events = [
        (
            upload,
            photo | {SUBMISSION_CONTENT_KEY: {"id": "photo-send", "more": True}},
            EventKind.MEDIA,
        ),
        (text, extra, EventKind.MESSAGE),
    ]
    if second_upload:
        events[1:1] = [
            ("$describe", extra | {"body": "Describe the first photo"}, EventKind.MESSAGE),
            ("$other-photo", photo, EventKind.MEDIA),
        ]

    async def arrive() -> None:
        for timestamp, (event_id, content, kind) in enumerate(events if upload_first else reversed(events), start=2):
            await _dispatch_room_message(turn, event_id, timestamp, content, kind=kind)
            visible.append(
                make_visible_message(event_id=event_id, content=content, timestamp=timestamp, thread_id=thread),
            )

    model = turn.models["default"]
    if not idle:
        model.turns.extend([_first_batch_during(arrive), answer("Finished.")])
    model.turns.extend(
        [answer('{"action":"respond","reason":"They asked for help."}'), answer("Next.")]
        if adaptive
        else [answer("Next.")],
    )
    if not upload_first or second_upload:
        model.turns.append(answer("Looked."))
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        if idle:
            await arrive()
        else:
            await turn.runner.generate_response(_first_request(thread_id=thread))
        await _wait_shown(turn, "Next.")
        if not upload_first:
            assert await turn.bot.journal_principal().is_pending(upload)
        await drain_coalescing(turn.bot)

    assert [
        call.kwargs["ready_result"].pending_event.text_debounce_seconds
        for call in admissions.call_args_list
        if call.kwargs.get("source_event_id") == text
    ] == [5.0 if adaptive else 0.0]
    if upload_first:
        record = await turn.bot._turn_store.get_turn_record(text)
        assert record is not None
        assert record.completed
        expected_sources = ("$other-photo" if second_upload else upload, text)
        assert record.source_event_ids == expected_sources
        expected_requests = 2 if second_upload else (1 if idle else 3)
        assert len(model.requests) == expected_requests + int(adaptive)
        if second_upload:
            assert _current_images(model.requests[0]) == [image_bytes()]
            first_record = await turn.bot._turn_store.get_turn_record("$describe")
            assert first_record is not None
            assert first_record.completed
            assert first_record.source_event_ids == (upload, "$describe")
        assert any(
            "Focus on color" in str(message.content)
            for message in model.requests[-1].messages
            if not message.from_history
        )
    else:
        await _assert_settled(turn, text)
        await _assert_settled(turn, upload)
        assert len(model.requests) == 4
        assert any("Focus on color" in content for content in _contents(model.requests[-2]))
        assert not _current_images(model.requests[-2])
    assert _current_images(model.requests[-1]) == [image_bytes()]


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize("following", ["plain", "joined", "open"])
async def test_off_room_marked_caption_cannot_supersede_the_neighboring_photo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    following: str,
) -> None:
    """Off-room mentions preserve ordinary batching, and open sends protect earlier queued photos."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": []})
    turn.bot.config.agents["general"].thread_mode = "thread"
    room = _research_room(turn, joined=False)
    turn.bot.client.rooms[_ROOM] = room
    human = "@writer:localhost"
    room.add_member(human, None, None)
    if following == "open":
        monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", 0.15)
    thread = "$thread"
    visible = [make_visible_message(sender=_AGENT_ID, body="Earlier reply", thread_id=thread)]

    async def read_history(*_args: object, **_kwargs: object) -> ThreadHistoryResult:
        return thread_history_result(visible, is_full_history=True)

    monkeypatch.setattr(ConversationResolver, "fetch_thread_history", read_history)
    monkeypatch.setattr(ConversationResolver, "_dispatch_thread_snapshot", read_history)
    photos = {"plain": image_bytes(), "marked": image_bytes((80, 61))}

    async def download(mxc: str, **_kwargs: object) -> nio.DownloadResponse:
        media_id = mxc.rsplit("/", 1)[-1]
        return nio.DownloadResponse(body=photos[media_id], content_type="image/png", filename=f"{media_id}.png")

    turn.bot.client.download = AsyncMock(side_effect=download)
    relation = {"rel_type": "m.thread", "event_id": thread}
    mark = {"id": "photo-send", "more": True}
    events = [
        ("$plain", {"msgtype": "m.image", "body": "plain.png", "url": "mxc://localhost/plain"}),
        (
            "$marked",
            {"msgtype": "m.image", "body": "marked.png", "url": "mxc://localhost/marked", SUBMISSION_CONTENT_KEY: mark},
        ),
        (
            "$caption",
            {
                "msgtype": "m.text",
                "body": "Research, check this one",
                "m.mentions": {"user_ids": [_RESEARCH_ID]},
                SUBMISSION_CONTENT_KEY: mark | {"more": False},
            },
        ),
        ("$text", {"msgtype": "m.text", "body": "Now check the colors"}),
    ]

    if following == "joined":
        events[-1][1]["m.mentions"] = {"user_ids": [human]}
    if following == "open":
        events.pop(2)

    async def arrive() -> None:
        for timestamp, (event_id, body) in enumerate(events, start=2):
            content = body | {MID_TURN_MODE_KEY: "queue", "m.relates_to": relation}
            kind = EventKind.MEDIA if "url" in content else EventKind.MESSAGE
            await _dispatch_room_message(turn, event_id, timestamp, content, kind=kind)
            visible.append(
                make_visible_message(event_id=event_id, content=content, timestamp=timestamp, thread_id=thread),
            )

    model = turn.models["default"]
    model.turns.extend(
        [_first_batch_during(arrive), answer("Finished."), answer("First."), answer("Second."), answer("Text.")],
    )
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request(thread_id=thread))
        await drain_coalescing(turn.bot)

    expected = [[photos["plain"]], [photos["marked"]]] if following == "open" else [list(photos.values())]
    assert [_current_images(request) for request in model.requests[2:]] == expected
    assert any(
        "Now check the colors" in str(message.content)
        for message in model.requests[-1].messages
        if not message.from_history
    ) is (following != "joined")


@pytest.mark.parametrize(
    "earlier",
    ["legacy", "legacy-with-prompt-close", "marked", "marked-before-voice", "superseded-by-text"],
)
@pytest.mark.parametrize("degraded", [False, True], ids=["full-history", "journal-fallback"])
async def test_queued_media_caption_cannot_supersede_an_in_flight_photo(  # noqa: C901, PLR0915 - real dispatch and journal
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    earlier: str,
    *,
    degraded: bool,
) -> None:
    """Batch a prompt close with a debouncing photo; once flushed, only independent text can supersede it."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [answer("First."), answer("Second.")]},
    )
    turn.bot.config.agents["general"].thread_mode = "thread"
    room = _room()
    room.members_synced = True
    turn.bot.client.rooms[_ROOM] = room
    thread = "$thread:localhost"
    visible = [
        make_visible_message(event_id=thread, sender=_REQUESTER, body="Question"),
        make_visible_message(sender=_AGENT_ID, body="Earlier reply", thread_id=thread),
    ]
    photos = {"first": image_bytes(), "second": image_bytes((80, 61))}
    prompt_close = earlier == "legacy-with-prompt-close"
    turn.bot.config.defaults.coalescing.debounce_ms = 200 if earlier == "legacy" else 1_000
    voice = earlier == "marked-before-voice"
    transcript = "Synthetic voice opener transcript"
    if voice:
        turn.bot.config.voice.enabled = True
        monkeypatch.setattr("mindroom.voice.handler._handle_voice_message", AsyncMock(return_value=transcript))

    async def download(mxc: str, **_kwargs: object) -> nio.DownloadResponse:
        if voice and mxc.endswith("/second"):
            return nio.DownloadResponse(body=b"OggS synthetic fixture", content_type="audio/ogg", filename="voice.ogg")
        return nio.DownloadResponse(body=photos[mxc.rsplit("/", 1)[-1]], content_type="image/png", filename="photo.png")

    turn.bot.client.download = AsyncMock(side_effect=download)
    gate = turn.bot._coalescing_gate
    queued, reading_history, release_history = asyncio.Event(), asyncio.Event(), asyncio.Event()
    wait_for_debounce = gate._wait_for_debounce
    wait_for_deadline = gate._wait_for_deadline
    waiting_or_dispatching, elapsed = asyncio.Event(), asyncio.Event()

    async def wait(entry: gate_module._GateEntry, deadline: float) -> bool:
        if not waiting_or_dispatching.is_set() and earlier in {"legacy", "legacy-with-prompt-close"}:
            assert deadline == entry.queue[0].receipt_time + turn.bot.config.defaults.coalescing.debounce_ms / 1_000
        waiting_or_dispatching.set()
        woke = await wait_for_deadline(entry, deadline)
        if not woke:
            elapsed.set()
        return woke

    async def debounce(key: CoalescingKey, entry: gate_module._GateEntry) -> gate_module._DebounceWaitResult:
        await queued.wait()  # Let the first photo and the next opener enter within the same debounce window.
        return await wait_for_debounce(key, entry)

    async def fetch_history(
        *_args: object,
        include_cross_room_forks: bool = True,
        **_kwargs: object,
    ) -> ThreadHistoryResult:
        # The strict dispatch retry also excludes cross-room forks; the subsequent model read need not degrade.
        if degraded and not include_cross_room_forks:
            return thread_history_result(
                visible[:2],
                is_full_history=False,
                diagnostics={THREAD_HISTORY_DEGRADED_DIAGNOSTIC: True},
            )
        return thread_history_result(visible, is_full_history=True)

    async def dispatch_history(*_args: object, **_kwargs: object) -> ThreadHistoryResult:
        waiting_or_dispatching.set()
        reading_history.set()
        await release_history.wait()
        return await fetch_history(include_cross_room_forks=False)

    monkeypatch.setattr(gate, "_wait_for_debounce", debounce)
    monkeypatch.setattr(gate, "_wait_for_deadline", wait)
    monkeypatch.setattr(ConversationResolver, "_dispatch_thread_snapshot", dispatch_history)
    monkeypatch.setattr(ConversationResolver, "fetch_thread_history", fetch_history)
    journal_guard = AsyncMock(wraps=has_newer_unresponded_journal_thread_event)
    monkeypatch.setattr("mindroom.turns.dispatch.has_newer_unresponded_journal_thread_event", journal_guard)
    fresh_text = earlier == "superseded-by-text"
    mark = {"id": "second-send", "more": True}

    async def arrive(source: str, timestamp: int, content: dict[str, object], kind: EventKind) -> None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread}
        if not prompt_close:
            content[MID_TURN_MODE_KEY] = "queue"
        visible.append(make_visible_message(event_id=source, content=content, timestamp=timestamp, thread_id=thread))
        await _dispatch_room_message(turn, source, timestamp, content, kind=kind)
        while gate.lanes.has_pending_source_event(source):  # noqa: ASYNC110 - wait for the event to join its gate
            await asyncio.sleep(0.001)

    first: dict[str, object] = {"msgtype": "m.image", "body": "first.png", "url": "mxc://localhost/first"}
    second = first | {"body": "second.png", "url": "mxc://localhost/second", SUBMISSION_CONTENT_KEY: mark}
    caption: dict[str, object] = {"msgtype": "m.text", "body": "A new request" if fresh_text else "Caption for second"}
    if voice:
        second.update(msgtype="m.audio", body="voice.ogg", info={"mimetype": "audio/ogg"})
    if earlier in {"marked", "marked-before-voice"}:
        first[SUBMISSION_CONTENT_KEY] = {"id": "first-send", "more": False}
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await arrive("$first", 2, first, EventKind.MEDIA)
        if not fresh_text:
            await arrive("$second", 3, second, EventKind.MEDIA)
            caption[SUBMISSION_CONTENT_KEY] = mark | {"more": False}
        queued.set()
        if prompt_close:
            await waiting_or_dispatching.wait()
        else:
            await reading_history.wait()
            if earlier == "legacy":
                assert elapsed.is_set()  # The photo must leave its original quiet window before the caption arrives.
        await arrive("$caption", 4, caption, EventKind.MESSAGE)
        assert gate.has_pending_source_event("$caption")
        release_history.set()
        await drain_coalescing(turn.bot)

    requests = turn.models["default"].requests
    if prompt_close:
        assert [_current_images(request) for request in requests] == [list(photos.values())]
        record = await turn.bot._turn_store.get_turn_record("$caption")
        assert record is not None
        assert record.completed
        assert record.source_event_ids == ("$first", "$second", "$caption")
        return

    assert any(call.kwargs["event"].event_id == "$first" for call in journal_guard.await_args_list) is degraded
    assert [_current_images(request) for request in requests] == (
        [[]] if fresh_text else [[photos["first"]], [] if voice else [photos["second"]]]
    )
    if voice:
        assert any(transcript in text for text in _contents(requests[-1]))
    first_turn = await turn.bot._turn_store.get_turn_record("$first")
    last_turn = await turn.bot._turn_store.get_turn_record("$caption")
    assert first_turn is None if fresh_text else first_turn is not None and first_turn.source_event_ids == ("$first",)
    assert last_turn is not None
    assert last_turn.source_event_ids == (("$caption",) if fresh_text else ("$second", "$caption"))
    for source in ("$first", *last_turn.source_event_ids):
        assert not await turn.bot.journal_principal().is_pending(source)


@pytest.mark.usefixtures("tools", "enforce_turn_authorization")
@pytest.mark.parametrize("steer_first", [True, False], ids=["steer-first", "queue-first"])
@pytest.mark.parametrize("send_kind", ["photo", "inherited-caption", "thread-steer-text", "thread-queue-text"])
async def test_off_room_queue_cannot_mask_a_steered_photo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    steer_first: bool,
    send_kind: str,
) -> None:
    """An independent off-room send cannot suppress the follow-up that stopped this reply."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": []})
    thread = "$thread:localhost" if send_kind.startswith("thread-") else None
    multipart = send_kind == "inherited-caption"
    config = turn.bot.config
    config.rooms[_ROOM] = RoomConfig(reply_mode="auto" if thread else "mentions")
    config.agents["general"].thread_mode = "thread" if thread else "room"
    config.agents["general"].access = ResponderAccessConfig(users=[_REQUESTER])
    config.agents["research"] = AgentConfig(
        display_name="Research",
        access=ResponderAccessConfig(users=[_REQUESTER], current_room_members=False),
    )
    persist_entity_accounts(config, turn.bot.runtime_paths)
    room = _room()
    room.members_synced = True
    turn.bot.client.rooms[_ROOM] = room
    photos = {"steer": image_bytes((73, 53)), "queue": image_bytes((79, 59))}

    async def download(mxc: str, **_kwargs: object) -> nio.DownloadResponse:
        return nio.DownloadResponse(body=photos[mxc.rsplit("/", 1)[-1]], content_type="image/png", filename="photo.png")

    turn.bot.client.download = AsyncMock(side_effect=download)
    visible = [make_visible_message(sender=_AGENT_ID, body="Earlier reply", timestamp=1, thread_id=thread)]

    async def history(*_args: object, **_kwargs: object) -> ThreadHistoryResult:
        return thread_history_result(visible, is_full_history=True)

    monkeypatch.setattr(ConversationResolver, "fetch_thread_history", history)
    monkeypatch.setattr(ConversationResolver, "_dispatch_thread_snapshot", history)
    gate = turn.bot._coalescing_gate
    relation = {"m.relates_to": {"rel_type": "m.thread", "event_id": thread}} if thread else {}

    def send(mode: str) -> dict[str, object]:
        if send_kind == f"thread-{mode}-text":
            return relation | {"msgtype": "m.text", "body": "Check this too", MID_TURN_MODE_KEY: mode}
        return relation | {
            "msgtype": "m.image",
            "body": "photo.png",
            "url": f"mxc://localhost/{mode}",
            MID_TURN_MODE_KEY: mode,
            SUBMISSION_CONTENT_KEY: {"id": mode, "more": mode == "queue" and multipart},
        }

    steering = [(_STEER, send("steer"))]
    queued = [("$off-room", send("queue") | {"m.mentions": {"user_ids": [_RESEARCH_ID]}})]
    if multipart:
        queued.append(
            (
                "$caption",
                {
                    "msgtype": "m.text",
                    "body": "Look at this",
                    MID_TURN_MODE_KEY: "queue",
                    SUBMISSION_CONTENT_KEY: {"id": "queue", "more": False},
                },
            ),
        )
    arrivals = steering + queued if steer_first else queued + steering

    async def arrive() -> None:
        for ts, (source, content) in enumerate(arrivals, start=2):
            visible.append(make_visible_message(event_id=source, content=content, timestamp=ts, thread_id=thread))
            await _dispatch_room_message(
                turn,
                source,
                ts,
                content,
                kind=EventKind.MEDIA if "url" in content else EventKind.MESSAGE,
            )
            while gate.lanes.has_pending_source_event(source):  # noqa: ASYNC110 - wait for receipt handoff to the gate
                await asyncio.sleep(0.001)
            assert gate.has_pending_source_event(source)

    model = turn.models["default"]
    model.turns.extend([_first_batch_during(arrive), answer("Next.")])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request(thread_id=thread))
        await drain_coalescing(turn.bot)

    _assert_steered(_last_edit(turn, (await _reply(turn, _SOURCE)).event_id))
    sources = tuple(source for source, _ in arrivals)
    assert sum(write.get("m.relates_to", {}).get("rel_type") != "m.replace" for write in turn.homeserver.writes) == 2
    assert [_current_images(request) for request in model.requests] == [
        [],
        [photos["steer" if source == _STEER else "queue"] for source, content in arrivals if "url" in content],
    ]
    for source in sources:
        record = await turn.bot._turn_store.get_turn_record(source)
        assert record is not None
        assert record.completed
        assert record.source_event_ids == sources
        assert not await turn.bot.journal_principal().is_pending(source)
        assert not turn.bot._turn_store.has_live_turn_claim(source)


@pytest.mark.parametrize("degraded", [False, True], ids=["full-history", "journal-fallback"])
async def test_newer_bare_media_submission_does_not_supersede_an_image_loading_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    degraded: bool,
) -> None:
    """An unaddressed media close cannot replace an earlier turn whose image is absent from text history."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [answer("First photo."), answer("Next two.")]},
    )
    turn.bot.config.agents["general"].thread_mode = "thread"
    room = _room()
    room.members_synced = True
    turn.bot.client.rooms[_ROOM] = room
    thread = "$thread:localhost"
    visible = [
        make_visible_message(event_id=thread, sender=_REQUESTER, body="Thread root", timestamp=1),
        make_visible_message(sender=_AGENT_ID, body="Earlier reply", timestamp=2, thread_id=thread),
    ]
    entered, release = asyncio.Event(), asyncio.Event()

    async def read_history(*_args: object, **_kwargs: object) -> ThreadHistoryResult:
        return thread_history_result(
            visible,
            is_full_history=not degraded,
            diagnostics={THREAD_HISTORY_DEGRADED_DIAGNOSTIC: True} if degraded else None,
        )

    async def read_dispatch_history(*args: object, **kwargs: object) -> ThreadHistoryResult:
        entered.set()
        await release.wait()
        return await read_history(*args, **kwargs)

    monkeypatch.setattr(ConversationResolver, "fetch_thread_history", read_history)
    monkeypatch.setattr(ConversationResolver, "_dispatch_thread_snapshot", read_dispatch_history)
    photos = {"earlier": image_bytes((73, 53)), "open": image_bytes((79, 59)), "close": image_bytes((83, 61))}

    async def download(mxc: str, **_kwargs: object) -> nio.DownloadResponse:
        return nio.DownloadResponse(body=photos[mxc.rsplit("/", 1)[-1]], content_type="image/png", filename="photo.png")

    turn.bot.client.download = AsyncMock(side_effect=download)

    async def send_photo(name: str, timestamp: int, *, more: bool | None = None) -> None:
        event_id = f"${name}:localhost"
        content = {
            "msgtype": "m.image",
            "body": "photo.png",
            "url": f"mxc://localhost/{name}",
            "m.relates_to": {"rel_type": "m.thread", "event_id": thread},
            MID_TURN_MODE_KEY: "queue",
        }
        if more is not None:
            content[SUBMISSION_CONTENT_KEY] = {"id": "next-send", "more": more}
        visible.append(
            make_visible_message(
                event_id=event_id,
                sender=_REQUESTER,
                content=content,
                timestamp=timestamp,
                thread_id=thread,
            ),
        )
        await _dispatch_room_message(turn, event_id, timestamp, content, kind=EventKind.MEDIA)
        gate = turn.bot._coalescing_gate
        while gate.lanes.has_pending_source_event(event_id):  # noqa: ASYNC110 - wait for real lane handoff
            await asyncio.sleep(0.001)

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        try:
            await send_photo("earlier", 1_000)
            await entered.wait()
            await send_photo("open", 1_020, more=True)
            await send_photo("close", 1_040, more=False)
        finally:
            release.set()
        await drain_coalescing(turn.bot)

    assert [_current_images(request) for request in turn.models["default"].requests] == [
        [photos["earlier"]],
        [photos["open"], photos["close"]],
    ]
    await _assert_settled(turn, "$earlier:localhost")


async def test_expired_interleaved_upload_survives_another_sends_later_caption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caption already owned by a running turn cannot replace the intervening image whose close never arrived."""
    finish, checked = asyncio.Event(), asyncio.Event()

    async def hold_reply() -> None:
        await finish.wait()

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [[Await(hold_reply), *answer("First photo.")], answer("Second photo.")]},
    )
    turn.bot.config.agents["general"].thread_mode = "thread"
    room = _room()
    room.members_synced = True
    turn.bot.client.rooms[_ROOM] = room
    _serve_photo(turn)
    thread, first, second, closer = "$thread:localhost", "$first:localhost", "$second:localhost", "$close:localhost"
    visible = [
        make_visible_message(event_id=thread, sender=_REQUESTER, body="Thread root", timestamp=1),
        make_visible_message(sender=_AGENT_ID, body="Earlier reply", timestamp=2, thread_id=thread),
    ]
    original_check = TurnDispatcher._blocked_before_plan

    async def read_history(*_args: object, **_kwargs: object) -> ThreadHistoryResult:
        return thread_history_result(visible, is_full_history=True)

    async def check(dispatcher: TurnDispatcher, prepared: _PreparedTextDispatch) -> bool:
        blocked = await original_check(dispatcher, prepared)
        if prepared.handled_turn.source_event_ids == (second,):
            checked.set()
        return blocked

    monkeypatch.setattr(ConversationResolver, "fetch_thread_history", read_history)
    monkeypatch.setattr(ConversationResolver, "_dispatch_thread_snapshot", read_history)
    monkeypatch.setattr(TurnDispatcher, "_blocked_before_plan", check)
    monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", 1.0)
    photo = {"msgtype": "m.image", "body": "photo.png", "url": "mxc://localhost/photo"}
    caption = {"msgtype": "m.text", "body": "Describe the first photo", "m.mentions": {"user_ids": [_AGENT_ID]}}
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        try:
            for timestamp, (source, submission, more, body, kind) in enumerate(
                [
                    (first, "first", True, photo, EventKind.MEDIA),
                    (second, "second", True, photo, EventKind.MEDIA),
                    (closer, "first", False, caption, EventKind.MESSAGE),
                ],
                start=10,
            ):
                content = body | {
                    "m.relates_to": {"rel_type": "m.thread", "event_id": thread},
                    MID_TURN_MODE_KEY: "queue",
                    SUBMISSION_CONTENT_KEY: {"id": submission, "more": more},
                }
                visible.append(
                    make_visible_message(
                        event_id=source,
                        sender=_REQUESTER,
                        content=content,
                        timestamp=timestamp,
                        thread_id=thread,
                    ),
                )
                await _dispatch_room_message(turn, source, timestamp, content, kind=kind)
            await checked.wait()
        finally:
            finish.set()
        await drain_coalescing(turn.bot)

    record = await turn.bot._turn_store.get_turn_record(closer)
    assert record is not None
    assert record.source_event_ids == (first, closer)
    assert [_current_images(request) for request in turn.models["default"].requests] == [[image_bytes()]] * 2
    await _assert_settled(turn, second)


@pytest.mark.usefixtures("tools")
async def test_live_debounce_cannot_cut_off_a_ready_submission_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A quiet-window cutoff for independent uploads cannot cut a ready composer send in half."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": [answer("Looked."), answer("Extra.")]})
    turn.bot.config.defaults.coalescing.debounce_ms = 200
    turn.bot.client.rooms[_ROOM] = _room()
    _serve_photo(turn)
    photo = {"msgtype": "m.image", "body": "photo.png", "url": "mxc://localhost/photo"}
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await _dispatch_room_message(
            turn,
            "$marked-image",
            2,
            photo | {SUBMISSION_CONTENT_KEY: {"id": "upload", "more": True}},
            kind=EventKind.MEDIA,
        )
        await _dispatch_room_message(turn, "$legacy-image", 3, photo, kind=EventKind.MEDIA)
        await asyncio.sleep(0.25)  # Leave the independent upload's quiet window, not the submission hold.
        await _dispatch_room_message(
            turn,
            "$marked-caption",
            4,
            {"msgtype": "m.text", "body": "Look at this", SUBMISSION_CONTENT_KEY: {"id": "upload", "more": False}},
        )
        await _wait_shown(turn, "Looked.")
        await drain_coalescing(turn.bot)

    first = turn.models["default"].requests[0]
    assert any("Look at this" in content for content in _contents(first))
    assert _current_images(first) == [image_bytes(), image_bytes()]
    record = await turn.bot._turn_store.get_turn_record("$marked-caption")
    assert record is not None
    assert record.source_event_ids == ("$marked-image", "$legacy-image", "$marked-caption")


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize("addresses", [["other"], ["self", "other"], ["other", "self"]])
async def test_legacy_caption_uses_the_same_upload_for_attention_and_batching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    addresses: list[str],
) -> None:
    """A marked close does not separate an unmarked upload from its caption in only one of the two decisions."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": []})
    other = "@mindroom_research:localhost"
    turn.bot.config.agents["research"] = AgentConfig(display_name="Research", rooms=[_ROOM])
    persist_entity_accounts(turn.bot.config, turn.bot.runtime_paths)
    room = _room(other)
    room.members_synced = True
    turn.bot.client.rooms[_ROOM] = room
    _serve_photo(turn)
    photo = {"msgtype": "m.image", "body": "photo.png", "url": "mxc://localhost/photo"}

    async def arrive() -> None:
        await _dispatch_room_message(
            turn,
            "$marked-image",
            2,
            photo | {MID_TURN_MODE_KEY: "queue", SUBMISSION_CONTENT_KEY: {"id": "upload", "more": True}},
            kind=EventKind.MEDIA,
        )
        await _dispatch_room_message(
            turn,
            "$legacy-image",
            3,
            photo | {MID_TURN_MODE_KEY: "steer"},
            kind=EventKind.MEDIA,
        )
        await _dispatch_room_message(
            turn,
            "$marked-caption",
            4,
            {
                "msgtype": "m.text",
                "body": "Look at this",
                "m.mentions": {"user_ids": [_AGENT_ID]},
                MID_TURN_MODE_KEY: "queue",
                SUBMISSION_CONTENT_KEY: {"id": "upload", "more": False},
            },
        )
        for index, address in enumerate(addresses):
            content = {
                "msgtype": "m.text",
                "body": "Look at this one",
                "m.mentions": {"user_ids": [other if address == "other" else _AGENT_ID]},
                MID_TURN_MODE_KEY: "queue",
            }
            if index == 0:
                await _dispatch_room_message(turn, "$legacy-caption", 5, content)
            else:
                await _dispatch_room_message(
                    turn,
                    "$edit",
                    6,
                    {
                        "msgtype": "m.text",
                        "body": "* Look at this one",
                        "m.new_content": content,
                        "m.relates_to": {"rel_type": "m.replace", "event_id": "$legacy-caption"},
                    },
                )

    model = turn.models["default"]
    model.turns.extend([_first_batch_during(arrive), answer("Finished."), answer("Next.")])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request())
        await drain_coalescing(turn.bot)

    final = _last_edit(turn, (await _reply(turn, _SOURCE)).event_id)
    steers = addresses[-1] == "self"
    assert _completed_run_metadata(final).get("ended_for") == ("steer" if steers else None)
    assert _current_images(model.requests[-1]) == [image_bytes()] * (2 if steers else 1)
    record = await turn.bot._turn_store.get_turn_record("$legacy-caption" if steers else "$marked-caption")
    assert record is not None
    assert record.source_event_ids == (
        ("$marked-image", "$legacy-image", "$marked-caption", "$legacy-caption")
        if steers
        else ("$marked-image", "$marked-caption")
    )
    assert not await turn.bot.journal_principal().is_pending("$legacy-image")


def _thread_observers(helper: _Turn) -> tuple[_Turn, _Turn]:
    """Add a steward and a second eligible agent to the same runtime without replacing their ingress."""
    config, runtime = helper.bot.config, helper.bot.orchestrator
    for name in ("general", "writer"):
        config.agents[name].rooms = [_ROOM]
        config.agents[name].thread_mode = "thread"

    def observer(name: str) -> _Turn:
        user = AgentMatrixUser(
            agent_name=name,
            password=TEST_PASSWORD,
            display_name=name.title(),
            user_id=f"@mindroom_{name}:localhost",
        )
        bot = make_test_agent_bot(user, rooms=[_ROOM], orchestrator=runtime)
        bot.client = make_matrix_client_mock(user_id=user.user_id)
        install_runtime_journal_support(bot)
        return replace(helper, bot=bot)

    return observer(ROUTER_AGENT_NAME), observer("writer")


async def _projected_thread_messages(
    resolver: ConversationResolver,
    room_id: str,
    thread_id: str,
) -> Sequence[ResolvedVisibleMessage]:
    """Use the real journal's projected history as the homeserver's thread history."""
    store = resolver.deps.conversation_reader.store
    page = await store.read_conversation(room_id=room_id, thread_id=thread_id, limit=20)
    return projected_visible_messages(page)


def _published_routes(steward: _Turn) -> list[dict[str, Any]]:
    return [
        call.kwargs["content"]
        for call in steward.bot.client.room_send.await_args_list
        if call.kwargs["message_type"] == ROUTE_EVENT_TYPE
    ]


async def _deliver_routes(
    routes: Sequence[dict[str, Any]],
    steward: _Turn,
    general: _Turn,
    writer: _Turn,
    *,
    timestamp: int,
) -> None:
    """Hand the steward's actual Matrix writes to the chosen recipient's event intake."""
    for index, content in enumerate(routes):
        recipient = general if content[ROUTE_EVENT_TYPE]["entity"] == _AGENT_ID else writer
        dispatcher = recipient.bot._journal_dispatcher
        room = recipient.bot.client.rooms[_ROOM]
        event = parsed_route(
            content,
            sender=steward.bot.matrix_id.full_id,
            event_id=f"$route{index}",
            origin_server_ts=timestamp + index,
        )
        await admit_dispatch_event(dispatcher, room, event, EventKind.ROUTE, EventClass.ACTIONABLE)
        await dispatcher.drain_once()


@pytest.mark.parametrize(
    "case",
    [
        "adaptive",
        "mentions",
        "placeholder",
        "context",
        "deleted",
        "retargeted",
        "relay",
        "edit-before-read",
        "edit-after-claim",
    ],
)
async def test_steered_follow_up_survives_stale_history(  # noqa: C901, PLR0915 - scripted journal and reply interleaving
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """An admitted history redaction must not leave the follow-up ownerless or revive a changed source."""
    helper = await _turn(tmp_path, monkeypatch, streaming=True, scripts={"default": []}, seed_source=False)
    router, writer = _thread_observers(helper)
    redaction_race = case not in {"adaptive", "mentions"}
    keeps_mention = case in {"edit-before-read", "edit-after-claim"}
    if case == "adaptive":
        helper.bot.config.agents["general"].participation = ParticipationConfig(debounce_seconds=1)
    if case == "mentions":
        helper.bot.config.rooms[_ROOM] = RoomConfig(reply_mode="mentions")
    thread, context_id = "$thread", "$context"
    threaded: dict[str, object] = {"msgtype": "m.text", "m.relates_to": {"rel_type": "m.thread", "event_id": thread}}
    old_context = "Omit this old context."
    bob = "@bob:localhost"
    for observer in (helper, router, writer):
        room = _room(_RELAY_SENDER)
        room.add_member(bob, "Bob", None)
        room.members_synced = True
        observer.bot.client.rooms[_ROOM] = room
        await _dispatch_room_message(
            observer,
            thread,
            1,
            {"msgtype": "m.text", "body": "Earlier context."},
            sender=bob if case == "adaptive" else _REQUESTER,
            event_class=EventClass.CONTEXT_ONLY,
        )
    if case == "context":
        await _dispatch_room_message(
            helper,
            context_id,
            2,
            threaded | {"body": old_context},
            event_class=EventClass.CONTEXT_ONLY,
        )

    edited_source_read = False
    errors: list[str] = []

    async def edit_follow_up(mention: str) -> None:
        edited = {"msgtype": "m.text", "body": _STEER_TEXT, "m.mentions": {"user_ids": [mention]}}
        relation = {"rel_type": "m.replace", "event_id": _STEER}
        await _dispatch_room_message(helper, "$edit", 6, edited | {"m.new_content": edited, "m.relates_to": relation})

    async def read_projection(
        resolver: ConversationResolver,
        room_id: str,
        thread_id: str,
        **_kwargs: object,
    ) -> ThreadHistoryResult:
        nonlocal edited_source_read
        page = await resolver.deps.conversation_reader.store.read_conversation(
            room_id=room_id,
            thread_id=thread_id,
            limit=20,
        )
        messages = projected_visible_messages(page)
        edited_source_read |= any(message.latest_event_id == "$edit" for message in messages)
        return thread_history_result(messages, is_full_history=True)

    monkeypatch.setattr(ConversationResolver, "_read_thread_messages", read_projection)
    claim_reply = helper.runner._claim_reply_span

    async def edit_after_claim(
        request: ResponseRequest,
        *,
        history_scope: HistoryScope,
    ) -> ResponseRequest | SourceFate:
        claimed = await claim_reply(request, history_scope=history_scope)
        if request.sources.logical_source_event_ids == (_STEER,):
            assert (await _reply(helper, _STEER)).event_id is None
            await edit_follow_up(_AGENT_ID)
        return claimed

    if case == "edit-after-claim":
        monkeypatch.setattr(helper.runner, "_claim_reply_span", edit_after_claim)
    prepare = TurnStore.prepare_pending_response_source
    dispatch = helper.bot._journal_dispatcher
    room = helper.bot.client.rooms[_ROOM]

    async def redact(event_id: str) -> None:
        event = _redaction(event_id)
        event.event_id = event.source["event_id"] = f"$redaction-{event_id[1:]}"
        await admit_dispatch_event(dispatch, room, event, EventKind.REDACTION, EventClass.ACTIONABLE)

    async def admit_redaction_after_snapshot(
        store: TurnStore,
        *,
        target: MessageTarget,
        source_event_ids: tuple[str, ...],
        thread_history: Sequence[ResolvedVisibleMessage] = (),
    ) -> SourcePreparation:
        first_check = source_event_ids == (_STEER,) and not errors
        if first_check:
            first = await _reply(helper, _SOURCE)
            assert first.state is rl.ReplyState.GONE
            assert first.event_id in [call.args[1] for call in helper.bot.client.room_redact.await_args_list]
            removed = context_id if case == "context" else first.event_id
            assert removed is not None
            assert removed in {message.event_id for message in thread_history}
            await redact(removed)
        try:
            return await prepare(store, target=target, source_event_ids=source_event_ids, thread_history=thread_history)
        except RevisionSnapshotChangedError as exc:
            errors.append(str(exc))
            if first_check and case == "deleted":
                await redact(_STEER)
            if first_check and case in {"retargeted", "edit-before-read"}:
                await edit_follow_up(_AGENT_ID if keeps_mention else _RELAY_SENDER)
            raise

    if redaction_race:
        monkeypatch.setattr(TurnStore, "prepare_pending_response_source", admit_redaction_after_snapshot)

    async def arrive() -> None:
        first = await _reply(helper, _SOURCE)
        assert first.event_id is not None
        [placeholder] = helper.homeserver.writes
        follow_up = threaded | {"body": _STEER_TEXT}
        if keeps_mention:
            follow_up |= {"m.mentions": {"user_ids": [_AGENT_ID]}, "body": "Also prnit the date"}
        for observer in (router, writer, helper):
            if redaction_race and (observer is not helper or case != "context"):
                await _dispatch_room_message(
                    observer,
                    first.event_id,
                    4,
                    placeholder,
                    sender=_AGENT_ID,
                    event_class=EventClass.CONTEXT_ONLY,
                )
            await _dispatch_room_message(observer, _STEER, 5, follow_up)
            if observer is not helper:
                await drain_coalescing(observer.bot)
        await asyncio.Future[None]()

    async def relay() -> None:
        if case == "relay":
            await admit_dispatch_event(
                dispatch,
                room,
                parsed_route(
                    {
                        "body": _STEER_TEXT,
                        ROUTE_EVENT_TYPE: {"entity": _AGENT_ID, "event_ids": [_STEER], "thread_id": thread},
                        ORIGINAL_SENDER_KEY: _REQUESTER,
                        SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                        MID_TURN_MODE_KEY: "steer",
                    },
                    sender=router.bot.matrix_id.full_id,
                    origin_server_ts=6,
                ),
                EventKind.ROUTE,
                EventClass.ACTIONABLE,
            )
            await dispatch.drain_once()

    model = helper.models["default"]
    delivered = "Follow-up answer."
    model.turns.extend([[Await(arrive)], [Await(relay), *answer(delivered)]])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await _dispatch_room_message(
            helper,
            _SOURCE,
            3,
            threaded | {"body": "General, please answer", "m.mentions": {"user_ids": [_AGENT_ID]}},
        )
        await drain_coalescing(helper.bot)
        await dispatch.drain_once()
        if retry := dispatch._worker._room_retries.get(_ROOM):
            await retry.task
            await dispatch.drain_once()
        await drain_coalescing(helper.bot)

    assert (await _reply(helper, _SOURCE)).state is rl.ReplyState.GONE
    assert errors == (["Conversation revision changed before locked response preparation"] if redaction_race else [])
    assert edited_source_read is (keeps_mention or case == "retargeted")
    for observer in (router, writer):
        assert not await observer.bot.journal_principal().is_pending(_STEER)
        assert await observer.bot.journal_principal().replies.for_sources((_STEER,)) is None
        observer.bot.client.room_send.assert_not_awaited()
    if case in {"deleted", "retargeted"}:
        assert not await helper.bot.journal_principal().is_pending(_STEER)
        assert await helper.bot.journal_principal().replies.for_sources((_STEER,)) is None
        assert len(model.requests) == 1
        return
    assert (await _reply(helper, _STEER)).state is rl.ReplyState.COMPLETED
    await _assert_settled(helper, _STEER)
    assert len(model.requests) == 2
    if not keeps_mention:
        assert any(_STEER_CONTINUATION_LINE in text for text in _contents(model.requests[-1]))
    if case == "context":
        assert all(old_context not in text for text in _contents(model.requests[-1]))
    if case == "relay":
        assert not await helper.bot.journal_principal().is_pending("$route")
    assert helper.homeserver.statuses.count("completed") == 1
    assert helper.homeserver.bodies[-1] == delivered


@pytest.mark.usefixtures("tools", "enforce_turn_authorization")
@pytest.mark.parametrize("submission", ["legacy-audio", "open-photo", "closed-photo", "off-room-photo", "mixed"])
async def test_steward_relay_uses_the_completed_sends_mode(  # noqa: C901, PLR0915 - exercise real journal handoff
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    submission: str,
) -> None:
    """Relay Steer only for an eligible send, including when an independent off-room send shares the batch."""
    legacy = submission == "legacy-audio"
    mixed = submission == "mixed"
    off_room = submission in {"off-room-photo", "mixed"}
    closed = submission in {"closed-photo", "off-room-photo", "mixed"}
    scripts = {"default": [], "judge": [answer(_WAIT)]}
    if off_room:
        fallback = "writer" if mixed else "general"
        scripts["route"] = [answer(f'{{"entity_name":"{fallback}","reasoning":"A candidate can help"}}')]
    turn = await _flow(tmp_path, monkeypatch, scripts=scripts, judge=True)
    router, writer = _thread_observers(turn)
    turn.bot.orchestrator.steward = ROUTER_AGENT_NAME
    config = turn.bot.config
    for name in ("general", "writer"):
        config.agents[name].thread_mode = "thread" if mixed else "room"
        config.agents[name].access = ResponderAccessConfig(users=[_REQUESTER])
    thread = "$thread:localhost" if mixed else None
    relation = {"m.relates_to": {"rel_type": "m.thread", "event_id": thread}} if mixed else {}
    room = _room(_RELAY_SENDER)
    room.add_member(router.bot.matrix_id.full_id, "Steward", None)
    room.add_member(writer.bot.matrix_id.full_id, "Writer", None)
    room.members_synced = True
    for observer in (turn, router, writer):
        observer.bot.client.rooms[_ROOM] = room
    if off_room:
        config.rooms[_ROOM] = RoomConfig(reply_mode="auto")
        config.models["route"] = ModelConfig(provider="openai", id="route")
        config.router.model = "route"
        config.agents["research"] = AgentConfig(
            display_name="Research",
            access=ResponderAccessConfig(users=[_REQUESTER], current_room_members=False),
        )
        persist_entity_accounts(config, turn.bot.runtime_paths)
    else:
        monkeypatch.setattr(
            "mindroom.router.relay.suggest_responder_for_message",
            AsyncMock(return_value=ResponderSelection("general")),
        )
    monkeypatch.setattr("mindroom.voice.handler._download_audio", AsyncMock(return_value=None))
    if not legacy:
        monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", 5.0 if closed else 0.15)
        for observer in (turn, router):
            _serve_photo(observer)
    routes: list[dict[str, Any]] = []
    local_modes: list[MidTurnMode] = []
    # The steward can have a previous dispatch in flight when the new burst arrives.
    entered, release = asyncio.Event(), asyncio.Event()
    original_dispatch = TurnDispatcher.dispatch_turn

    async def dispatch(dispatcher: TurnDispatcher, batch: PreparedTurn) -> bool:
        if dispatcher.deps.agent_name == ROUTER_AGENT_NAME and batch.handled_turn.source_event_ids == ("$prior",):
            entered.set()
            await release.wait()
        return await original_dispatch(dispatcher, batch)

    if thread is not None:
        history = thread_history_result(
            [
                make_visible_message(event_id=thread, sender=_REQUESTER, body="Question", timestamp=1),
                make_visible_message(sender=_AGENT_ID, body="Earlier General", timestamp=2, thread_id=thread),
                make_visible_message(sender=_RELAY_SENDER, body="Earlier Writer", timestamp=3, thread_id=thread),
            ],
            is_full_history=True,
        )
        monkeypatch.setattr(ConversationResolver, "_read_thread_messages", AsyncMock(return_value=history))
        monkeypatch.setattr(TurnDispatcher, "dispatch_turn", dispatch)

    def receipt_order() -> list[tuple[str, dict[str, object], EventKind]]:
        source = "$audio" if legacy else "$photo"
        content: dict[str, object] = {
            "msgtype": "m.audio",
            "body": "note.ogg",
            "url": "mxc://localhost/audio",
            MID_TURN_MODE_KEY: "queue" if off_room else "steer",
        }
        if not legacy:
            content.update(
                {
                    "msgtype": "m.image",
                    "body": "photo.png",
                    "url": "mxc://localhost/photo",
                    SUBMISSION_CONTENT_KEY: {"id": "send", "more": True},
                },
            )
        closing = content | {SUBMISSION_CONTENT_KEY: {"id": "send", "more": False}, MID_TURN_MODE_KEY: "queue"}
        if submission == "off-room-photo":
            content["m.mentions"] = {"user_ids": [_RESEARCH_ID]}
        if off_room:
            closing = {
                "msgtype": "m.text",
                "body": "Look at the photo",
                MID_TURN_MODE_KEY: "queue" if mixed else "steer",
                SUBMISSION_CONTENT_KEY: {"id": "send", "more": False},
            }
        if mixed:
            closing["m.mentions"] = {"user_ids": [_RESEARCH_ID]}
        events = [(source, content, EventKind.MEDIA)]
        if closed:
            events.append(("$last", closing, EventKind.MESSAGE if off_room else EventKind.MEDIA))
        if mixed:
            events.insert(
                0,
                (_STEER, {"msgtype": "m.text", "body": _STEER_TEXT, MID_TURN_MODE_KEY: "steer"}, EventKind.MESSAGE),
            )
        return events

    events = receipt_order()
    source_ids = [event_id for event_id, _, _ in events]

    async def arrive() -> None:
        try:
            if mixed:
                await _dispatch_room_message(
                    router,
                    "$prior",
                    1,
                    relation
                    | {
                        "msgtype": "m.text",
                        "body": "Earlier question",
                        MID_TURN_MODE_KEY: "queue",
                        "m.mentions": {"user_ids": [_AGENT_ID]},
                    },
                )
                await entered.wait()
            for observer in (turn, router):
                for timestamp, (event_id, part, kind) in enumerate(events, start=2):
                    await _dispatch_room_message(observer, event_id, timestamp, relation | part, kind=kind)
        finally:
            release.set()
        # Watch normal gate expiry, not drain_all (which would flush the opener early).
        gate = router.bot._coalescing_gate
        while any(gate.has_pending_source_event(event_id) for event_id in source_ids):  # noqa: ASYNC110 - allow the actual deadline to expire
            await asyncio.sleep(0.001)
        queue = turn.runner.lifecycle_coordinator._conversation_for(_target(thread_id=thread))
        local_modes.extend(message.mode for message in queue.pending_message_snapshot())
        if not mixed:
            assert all(message.text is None for message in queue.pending_message_snapshot())
        routes.extend(
            route for route in _published_routes(router) if set(source_ids) & set(route[ROUTE_EVENT_TYPE]["event_ids"])
        )
        await _deliver_routes(routes, router, turn, writer, timestamp=5 if mixed else 4)
        if off_room:
            while turn.bot._coalescing_gate.lanes.has_pending_source_event("$route0"):  # noqa: ASYNC110
                await asyncio.sleep(0.001)

    model = turn.models["default"]
    model.turns.extend(
        [_first_batch_during(arrive), answer("Finished."), answer("Audio follow-up.")],
    )
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request(thread_id=thread))
        await drain_coalescing(turn.bot)
    final = _last_edit(turn, (await _reply(turn, _SOURCE)).event_id)
    if not mixed:
        assert local_modes == (
            [MidTurnMode.STEER] if legacy else [MidTurnMode.QUEUE] if closed and not off_room else []
        )
    assert _completed_run_metadata(final).get("ended_for") == ("steer" if legacy or mixed else None)
    [route] = routes
    assert route[ROUTE_EVENT_TYPE]["event_ids"] == source_ids
    assert route[ROUTE_EVENT_TYPE]["entity"] == _AGENT_ID
    assert route[MID_TURN_MODE_KEY] == ("steer" if legacy or mixed else "queue")
    assert not turn.models["judge"].requests
    if off_room:
        assert len(turn.models["route"].requests) == (0 if mixed else 1)
        assert turn.homeserver.bodies[-1] == ("Finished." if mixed else "Audio follow-up.")
    if mixed:
        assert [_current_images(request) for request in model.requests] == [[], [image_bytes()]]


@pytest.mark.usefixtures("tools", "enforce_turn_authorization")
@pytest.mark.parametrize(
    ("between", "scope"),
    [
        ("none", "room"),
        ("handoff", "room"),
        *[(case, scope) for case in ("goal", "edit") for scope in ("room", "thread")],
    ],
)
async def test_unrelated_steward_handoff_keeps_a_submission_together(  # noqa: PLR0915 - real command and handoff ingress
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    between: str,
    scope: str,
) -> None:
    """Bob's standalone handoff or goal must not split Alice's send or redirect its closing Steer to General."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": []})
    router, writer = _thread_observers(turn)
    turn.bot.orchestrator.steward = router.bot.agent_name
    bob = "@bob:localhost"
    config = turn.bot.config
    config.rooms[_ROOM] = RoomConfig(reply_mode="auto")
    for name in ("general", "writer"):
        config.agents[name].thread_mode = scope
        config.agents[name].access = ResponderAccessConfig(users=[_REQUESTER, bob])
    config.agents["research"] = AgentConfig(display_name="Research", access=ResponderAccessConfig(users=[_REQUESTER]))
    persist_entity_accounts(config, turn.bot.runtime_paths)
    room = _room(bob)
    room.add_member(router.bot.matrix_id.full_id, "Router", None)
    room.add_member(writer.bot.matrix_id.full_id, "Writer", None)
    room.members_synced = True
    for observer in (turn, router):
        observer.bot.client.rooms[_ROOM] = room
    _serve_photo(turn)
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )
    mark = {"id": "photo", "more": True}
    thread = "$thread" if scope == "thread" else None
    relation = {"m.relates_to": {"rel_type": "m.thread", "event_id": thread}} if thread else {}
    batches: list[PreparedTurn] = []
    original_dispatch = TurnDispatcher.dispatch_turn

    async def dispatch(dispatcher: TurnDispatcher, batch: PreparedTurn) -> bool:
        if dispatcher.deps.response_runner is turn.runner:
            batches.append(batch)
        return await original_dispatch(dispatcher, batch)

    monkeypatch.setattr(TurnDispatcher, "dispatch_turn", dispatch)

    async def arrive() -> None:
        await _dispatch_room_message(
            turn,
            "$photo",
            2,
            relation
            | {
                "msgtype": "m.image",
                "body": "photo.png",
                "url": "mxc://localhost/photo",
                MID_TURN_MODE_KEY: "queue",
                SUBMISSION_CONTENT_KEY: mark,
                "m.mentions": {"user_ids": [_RESEARCH_ID]},
            },
            kind=EventKind.MEDIA,
        )
        if between == "handoff":
            await _dispatch_room_message(
                router,
                "$bob",
                3,
                {
                    "msgtype": "m.text",
                    "body": "What's the weather?",
                    MID_TURN_MODE_KEY: "queue",
                },
                sender=bob,
            )
            await drain_coalescing(router.bot)
            routes = _published_routes(router)
            [route] = routes
            assert route[ORIGINAL_SENDER_KEY] == bob
            assert route[ROUTE_EVENT_TYPE]["event_ids"] == ["$bob"]
            assert route[ROUTE_EVENT_TYPE]["entity"] == _AGENT_ID
            await _deliver_routes(routes, router, turn, writer, timestamp=4)
            assert turn.bot._coalescing_gate.has_pending_source_event("$route0")
        elif between in {"goal", "edit"}:
            goal = {"msgtype": "m.text", "body": "/goal status"}
            original = goal if between == "goal" else goal | {"body": "What's the weather?"}
            queued = relation | original | {MID_TURN_MODE_KEY: "queue"}
            await _dispatch_room_message(turn, "$bob", 3, queued, sender=bob)
            if between == "edit":
                edit = goal | {
                    "body": "* /goal status",
                    "m.new_content": goal,
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$bob"},
                }
                await _dispatch_room_message(turn, "$bob-edit", 4, edit, sender=bob)
            assert turn.bot._coalescing_gate.has_pending_source_event("$bob")
        await _dispatch_room_message(
            turn,
            "$caption",
            5,
            relation
            | {
                "msgtype": "m.text",
                "body": "Look at the photo",
                MID_TURN_MODE_KEY: "steer",
                SUBMISSION_CONTENT_KEY: mark | {"more": False},
            },
        )

    model = turn.models["default"]
    model.turns.extend([_first_batch_during(arrive), answer("Finished."), answer("Photo."), answer("Weather.")])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request(thread_id=thread))
        await drain_coalescing(turn.bot)

    final = _last_edit(turn, (await _reply(turn, _SOURCE)).event_id)
    assert _completed_run_metadata(final).get("ended_for") is None
    standalone = {"handoff": [("$route0",)], "goal": [("$bob",)], "edit": [("$bob",)], "none": []}
    assert [batch.handled_turn.source_event_ids for batch in batches] == [("$photo", "$caption"), *standalone[between]]
    assert [event.event_id for event in batches[0].media_events] == ["$photo"]
    assert batches[0].mid_turn_mode is MidTurnMode.QUEUE
    if between in {"goal", "edit"}:
        assert batches[1].handled_turn.disposition_for() is SourceDisposition.GOAL


@pytest.mark.usefixtures("tools", "enforce_turn_authorization")
@pytest.mark.parametrize(
    "case",
    [
        "thread",
        "scheduled-thread",
        "mixed",
        "mixed-auto",
        "redacted",
        "self",
        "other-steward",
        "late",
        "retarget",
        "posts",
        "multi-human",
        "mentions",
        "mentions-hidden",
        "mentions-unknown",
        "thread-hidden",
        "thread-unknown",
        "unjoined",
        "unreadable",
        "probe",
        "restart",
    ],
)
async def test_steer_follow_up_has_one_owner(  # noqa: C901, PLR0912, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Drive the original and the steward's response through event intake, not through fabricated plans."""
    models = {"default": [], "writer-model": []}
    seed = case not in {"probe", "scheduled-thread"}
    general = await _turn(tmp_path, monkeypatch, streaming=True, tools=[_TOOL], scripts=models, seed_source=seed)
    router, writer = _thread_observers(general)
    steward = {"self": general, "other-steward": writer}.get(case, router)
    general.bot.orchestrator.steward = steward.bot.agent_name
    writer_id = writer.bot.matrix_id.full_id
    writer.bot.config.agents["writer"].model = "writer-model"
    await writer.bot._reply_runtime.start()
    if case in {"mixed", "mixed-auto", "redacted"}:
        monkeypatch.setattr(TurnIngress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    thread = None if case.startswith("mentions") else "$thread"
    if thread is None:
        for name in ("general", "writer"):
            general.bot.config.agents[name].thread_mode = "room"
        general.bot.config.rooms[_ROOM] = RoomConfig(reply_mode="mentions")
    text = {"msgtype": "m.text", "body": _STEER_TEXT, MID_TURN_MODE_KEY: "steer"}
    if thread is not None:
        text["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread}
    config = general.bot.config
    for name in ("general", "writer"):
        config.agents[name].access = ResponderAccessConfig(users=[_REQUESTER])
    mention = "research" if case == "unjoined" else case.partition("-")[-1]
    if mention in {"hidden", "unknown", "research"}:
        config.agents["hidden"] = AgentConfig(
            display_name="Hidden",
            access=ResponderAccessConfig(users=["@owner:localhost"], current_room_members=False),
        )
        if mention == "research":
            config.agents[mention] = AgentConfig(
                display_name="Research",
                access=ResponderAccessConfig(users=[_REQUESTER]),
            )
        persist_entity_accounts(config, general.bot.runtime_paths)
        text["m.mentions"] = {"user_ids": [f"@mindroom_{mention}:localhost"]}
        if case.startswith("mentions"):
            text[SUBMISSION_CONTENT_KEY] = {"id": "steer", "more": False}
    observers = (general, writer, router) if steward is router else (general, writer)
    for observer in observers:
        room = _room()
        room.add_member(writer_id, "Writer", None)
        if steward is router:
            room.add_member(router.bot.matrix_id.full_id, "Router", None)
        room.members_synced = True
        observer.bot.client.rooms[_ROOM] = room

    request = _first_request(thread_id=thread)
    history = [
        make_visible_message(sender=_AGENT_ID, body="First fact", thread_id=thread),
        make_visible_message(sender=writer_id, body="Earlier fact", thread_id=thread),
        *request.thread_history,
    ]
    if case == "multi-human":
        history.append(make_visible_message(sender="@another:localhost", body="Another question", thread_id=thread))

    async def read_history(*_args: object, **_kwargs: object) -> ThreadHistoryResult:
        return thread_history_result(history, is_full_history=case != "unreadable")

    monkeypatch.setattr(ConversationResolver, "fetch_thread_history", read_history)
    monkeypatch.setattr(ConversationResolver, "_dispatch_thread_snapshot", read_history)
    judge = AsyncMock(return_value=ResponderSelection("writer"))
    monkeypatch.setattr("mindroom.router.relay.judge_thread_responder", judge)
    monkeypatch.setattr("mindroom.router.relay.suggest_responder_for_message", judge)

    async def receive(observer: _Turn) -> None:
        if case == "mixed-auto":
            earlier = text | {MID_TURN_MODE_KEY: "auto", "body": "Earlier detail."}
            await _dispatch_room_message(observer, "$queued", 4, earlier)
            await _dispatch_room_message(observer, _STEER, 5, {k: v for k, v in text.items() if k != MID_TURN_MODE_KEY})
            return
        await _dispatch_room_message(observer, _STEER, 4, text)
        if case in {"mixed", "redacted"}:
            await _dispatch_room_message(
                observer,
                "$queued",
                5,
                text | {MID_TURN_MODE_KEY: "queue", "body": "Queued detail."},
            )

    async def arrive() -> None:  # noqa: C901 - one journal interleaving per case
        for observer in observers:
            if case == "retarget":
                addressed = text | {"m.mentions": {"user_ids": [writer_id]}}
                edit = addressed | {
                    "m.new_content": addressed,
                    "m.relates_to": {"rel_type": "m.replace", "event_id": _STEER},
                }
                dispatcher = observer.bot._journal_dispatcher
                room = observer.bot.client.rooms[_ROOM]
                for event_id, content in [(_STEER, text), ("$retarget", edit)]:
                    event = nio.RoomMessageText.from_dict(
                        {
                            "event_id": event_id,
                            "sender": _REQUESTER,
                            "origin_server_ts": 4 if event_id == _STEER else 6,
                            "content": content,
                        },
                    )
                    await admit_dispatch_event(dispatcher, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)
                await dispatcher.drain_once()
            elif case != "late" or observer is not steward:
                await receive(observer)
        if case == "redacted":
            for observer in observers:
                dispatcher = observer.bot._journal_dispatcher
                room = observer.bot.client.rooms[_ROOM]
                event = _redaction("$queued")
                await admit_dispatch_event(dispatcher, room, event, EventKind.REDACTION, EventClass.ACTIONABLE)
                await dispatcher.drain_once()
        if case == "posts":
            history.extend(
                [
                    make_visible_message(sender=_REQUESTER, body=_STEER_TEXT, event_id=_STEER, thread_id=thread),
                    make_visible_message(sender=writer_id, body="A new fact", thread_id=thread),
                ],
            )
        if steward is not general and case != "late":
            await drain_coalescing(steward.bot)
            if case == "redacted":
                dispatcher = steward.bot._journal_dispatcher
                await dispatcher.drain_once()
                if retry := dispatcher._worker._room_retries.get(_ROOM):
                    await retry.task
                    await dispatcher.drain_once()
                await drain_coalescing(steward.bot)

    probe_delivery: asyncio.Task[None] | None = None

    async def arrive_before_output() -> None:
        nonlocal probe_delivery
        probe_delivery = asyncio.create_task(arrive())
        await asyncio.shield(probe_delivery)

    model, writer_model = general.models["default"], general.models["writer-model"]
    running = asyncio.Event()
    model.turns.extend(
        [
            [Await(arrive_before_output), *_FIRST_BATCH] if case == "probe" else _first_batch_during(arrive),
            _streams_then_blocks("Partial steer answer", running) if case == "restart" else answer("General answers."),
        ],
    )
    writer_model.turns.append(answer("Writer answers."))
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        if case == "probe":
            initial = text | {"body": "General, start.", "m.mentions": {"user_ids": [_AGENT_ID]}}
            await _dispatch_room_message(general, _SOURCE, 3, initial)
        elif case == "scheduled-thread":
            await _dispatch_room_message(
                general,
                _SOURCE,
                3,
                {
                    "body": "Check for changes.",
                    "msgtype": "m.text",
                    "m.mentions": {"user_ids": [_AGENT_ID]},
                    "m.relates_to": {"rel_type": "m.thread", "event_id": thread},
                    SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
                    ORIGINAL_SENDER_KEY: _REQUESTER,
                },
                sender=_AGENT_ID,
            )
        else:
            await general.runner.generate_response(request)
        await drain_coalescing(general.bot)
        if probe_delivery is not None:
            await probe_delivery
        if case == "late":
            await receive(steward)
            await drain_coalescing(steward.bot)
        routes = _published_routes(steward)
        await _deliver_routes(routes, steward, general, writer, timestamp=7)
        if case == "restart":
            await running.wait()
            partial = await _reply(general, "$route0")
            await general.runner.inbox.finish_process_shutdown(timeout_seconds=4)
            recovered = await _restart(general, monkeypatch, tmp_path, answer("Recovered steer answer."))
            recovered.bot.config.agents["general"].thread_mode = "thread"
            recovered.bot.config.agents["general"].access = config.agents["general"].access
            recovered.bot.orchestrator.steward = ROUTER_AGENT_NAME
            recovered.bot.client.rooms[_ROOM] = general.bot.client.rooms[_ROOM]
            await recovered.bot._take_over_replies()
            await recovered.bot._journal_dispatcher.drain_once()
            await drain_coalescing(recovered.bot)
            completed = await _reply(recovered, "$route0")
            assert (completed.reply_id, completed.state) == (partial.reply_id, rl.ReplyState.COMPLETED)
            assert (len(model.requests), len(recovered.models["default"].requests), len(writer_model.requests)) == (
                2,
                1,
                0,
            )
            return
        for observer in observers:
            dispatcher = observer.bot._journal_dispatcher
            if retry := dispatcher._worker._room_retries.get(_ROOM):
                await retry.task
                await dispatcher.drain_once()
            await drain_coalescing(observer.bot)

    sources = [(_STEER,)] + [(f"$route{i}",) for i in range(len(routes))]
    replies = [
        (observer.bot.agent_name, reply.reply_id)
        for observer in observers
        for ids in sources
        if (reply := await observer.bot.journal_principal().replies.for_sources(ids))
        and reply.state is rl.ReplyState.COMPLETED
    ]
    if case == "retarget":
        # The ordinary rules on main also leave this unaddressed original and late edit unanswered.
        assert (replies, len(model.requests), len(writer_model.requests), routes) == ([], 2, 0, [])
        return
    if case == "probe":
        assert (await _reply(general, _SOURCE)).state is rl.ReplyState.GONE
        assert (len(dict.fromkeys(replies)), len(routes), len(model.requests) + len(writer_model.requests)) == (1, 1, 2)
        return
    if case != "unjoined":
        assert (
            _completed_run_metadata(_last_edit(general, (await _reply(general, _SOURCE)).event_id))["ended_for"]
            == "steer"
        )
    expected = "writer" if case in {"late", "unjoined"} else "general"
    assert [name for name, _ in dict.fromkeys(replies)] == [expected]
    assert (len(model.requests), len(writer_model.requests)) == (
        1 + (expected == "general" or case == "unjoined"),
        expected == "writer",
    )
    assert judge.await_count == (case in {"late", "unjoined"})
    if mention in {"hidden", "unknown"}:
        assert [route[ROUTE_EVENT_TYPE]["entity"] for route in routes] == ([] if thread is None else [_AGENT_ID])
        reply = await _reply(general, _STEER if thread is None else "$route0")
        assert reply.event_id is not None
        assert visible_content_from_content(_last_edit(general, reply.event_id))["body"] == "General answers."
    if case in {"mixed", "redacted", "mixed-auto"}:
        expected_sources = {"mixed": [_STEER, "$queued"], "redacted": [_STEER], "mixed-auto": ["$queued", _STEER]}
        assert [route[ROUTE_EVENT_TYPE]["event_ids"] for route in routes] == [expected_sources[case]]
        assert routes[0][MID_TURN_MODE_KEY] == "steer"


@pytest.mark.usefixtures("tools", "enforce_turn_authorization")
@pytest.mark.parametrize("explicit_steer", [False, True], ids=["keyless", "steer"])
@pytest.mark.parametrize(
    "case",
    [
        "adaptive-plain-writer",
        "adaptive-writer-declines",
        "adaptive-writer-joins",
        "adaptive-no-participant",
        "denied-dm-team",
        "denied-thread-route",
        "denied-empty-thread",
        "numbered-answer",
        "numbered-caption",
        "numbered-edit",
        "numbered-answer-solo-before-output",
        "numbered-answer-solo-after-output",
        "numbered-caption-solo-before-output",
        "numbered-caption-solo-after-output",
        "unreadable-after-stop",
        "multi-human-after-stop",
        "steward-first",
        "steward-after-stop",
    ],
)
async def test_real_steer_preserves_the_reply_owner(  # noqa: C901, PLR0912, PLR0915 - scripted intake interleavings
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    *,
    explicit_steer: bool,
) -> None:
    """Stop a real reply and count who completes the follow-up, including any steward relay."""
    case, _, solo_timing = case.partition("-solo-")
    dm = case == "denied-dm-team"
    adaptive = case.startswith("adaptive-")
    writer_judges = case in {"adaptive-writer-declines", "adaptive-writer-joins"}
    numbered = case.startswith("numbered-")
    caption = case == "numbered-caption"
    edited = case == "numbered-edit"
    after_output = edited or solo_timing == "after-output"
    multi_human = adaptive or (numbered and not solo_timing) or case == "multi-human-after-stop"
    general = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        seed_source=False,
        tools=[_TOOL],
        scripts={"default": [], "writer-model": []},
    )
    router, writer = _thread_observers(general)
    writer.bot.client.room_send = AsyncMock(side_effect=general.homeserver.room_send)
    await writer.bot._reply_runtime.start()
    primary = writer if dm else general
    steward = general if dm else router
    observers = (router, writer, general)
    general.bot.orchestrator.steward = steward.bot.agent_name
    config = general.bot.config
    for name in ("general", "writer"):
        agent = config.agents[name]
        agent.access = ResponderAccessConfig(users=[_REQUESTER])
        if (adaptive and name == "general") or (writer_judges and name == "writer"):
            agent.participation = ParticipationConfig(debounce_seconds=0, judgment="disabled")
        if dm:
            agent.thread_mode = "room"
    if case.startswith("denied-"):
        config.router.access = ResponderAccessConfig(users=["@owner:localhost"], current_room_members=False)
    if dm:
        monkeypatch.setattr("mindroom.turn_policy.is_dm_room", AsyncMock(return_value=True))

    async def read_projection(
        resolver: ConversationResolver,
        room_id: str,
        thread_id: str,
        **_kwargs: object,
    ) -> ThreadHistoryResult:
        messages = await _projected_thread_messages(resolver, room_id, thread_id)
        return thread_history_result(messages, is_full_history=case != "unreadable-after-stop")

    monkeypatch.setattr(ConversationResolver, "_read_thread_messages", read_projection)
    judge = AsyncMock(return_value=ResponderSelection("writer"))
    monkeypatch.setattr("mindroom.router.relay.judge_thread_responder", judge)
    monkeypatch.setattr("mindroom.router.relay.suggest_responder_for_message", judge)
    thread = "$thread"
    text: dict[str, object] = {"msgtype": "m.text"}
    if not dm:
        text["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread}
    bob = "@bob:localhost"
    context: list[tuple[str, str, dict[str, object]]] = []
    if not dm:
        context.append((thread, bob if multi_human else _REQUESTER, {"msgtype": "m.text", "body": "Help me choose."}))
        if not adaptive and case != "denied-empty-thread":
            context.append(("$earlier-general", _AGENT_ID, text | {"body": "Earlier General fact."}))
        if numbered:
            context.append(("$request", _REQUESTER, text | {"body": "What are the options?"}))
            prompt = InteractivePrompt(
                "writer",
                "Which option?",
                {"1": "Proceed with copper"},
                {"1": "Copper"},
                "$request",
            )
            question = text | {"body": prompt.question_text} | interactive_prompt_content(prompt)
            context.append(("$question", _RELAY_SENDER, question))
        elif case not in {"adaptive-no-participant", "denied-empty-thread"}:
            context.append(("$earlier-writer", _RELAY_SENDER, text | {"body": "Earlier Writer fact."}))
    for observer in observers:
        room = _room(_RELAY_SENDER)
        room.add_member(router.bot.matrix_id.full_id, "Router", None)
        if multi_human:
            room.add_member(bob, "Bob", None)
        room.members_synced = True
        observer.bot.client.rooms[_ROOM] = room
        for timestamp, (event_id, sender, content) in enumerate(context, start=1):
            await _dispatch_room_message(
                observer,
                event_id,
                timestamp,
                content,
                sender=sender,
                event_class=EventClass.CONTEXT_ONLY,
            )

    if case in {"unreadable-after-stop", "multi-human-after-stop", "denied-empty-thread"}:
        original_delay = TurnIngress._adaptive_text_debounce_seconds

        async def delayed_after_reservation(
            ingress: TurnIngress,
            event: PreparedIngress,
            room: nio.MatrixRoom,
            *,
            facts: IngressFacts,
            key: CoalescingKey,
        ) -> float:
            # Let the stop finish before the source joins a coalescing lane, so there is no active follow-up marker.
            if event.event_id == _STEER and ingress.deps.response_runner is primary.runner:
                await primary.runner.lifecycle_coordinator.wait_for_thread_idle(_ROOM, thread)
            return await original_delay(ingress, event, room, facts=facts, key=key)

        monkeypatch.setattr(TurnIngress, "_adaptive_text_debounce_seconds", delayed_after_reservation)
    follow_up = text | {"body": "1." if edited else "1" if numbered else _STEER_TEXT}
    if caption:
        follow_up |= {"msgtype": "m.image", "filename": "photo.png", "url": "mxc://localhost/photo"}
        _serve_photo(general)
    if explicit_steer:
        follow_up[MID_TURN_MODE_KEY] = "steer"

    async def receive(observer: _Turn) -> None:
        kind = EventKind.MEDIA if caption else EventKind.MESSAGE
        await _dispatch_room_message(observer, _STEER, 5, follow_up, kind=kind)

    async def deliver() -> None:
        if case == "steward-first":
            assert (await primary.reply()).state is rl.ReplyState.ACTIVE
            await receive(steward)
            # Finish the steward's plan before General has seen the event or registered a stop.
            await drain_coalescing(steward.bot)
        for observer in observers:
            if observer is primary or (observer is steward and case in {"steward-first", "steward-after-stop"}):
                continue
            await receive(observer)
        await receive(primary)
        if edited:
            queue = general.runner.lifecycle_coordinator._conversation_for(_target(thread_id=thread))
            [queued] = queue.pending_message_snapshot()
            assert (queued.event_id, queued.text) == (_STEER, "1.")
            change = text | {"body": "1"}
            edit = change | {
                "body": "* 1",
                "m.new_content": change,
                "m.relates_to": {"rel_type": "m.replace", "event_id": _STEER},
            }
            for observer in observers:
                await _dispatch_room_message(observer, "$edit", 6, edit)

    delivery: asyncio.Task[None] | None = None

    async def arrive_before_output() -> None:
        nonlocal delivery
        delivery = asyncio.create_task(deliver())
        await asyncio.shield(delivery)
        await asyncio.Future[None]()

    general_model, writer_model = general.models["default"], general.models["writer-model"]
    first_model = writer_model if dm else general_model
    first_model.turns.append(
        _first_batch_during(deliver) if after_output else [Await(arrive_before_output)],
    )
    if writer_judges:
        action = "respond" if case == "adaptive-writer-joins" else "stay_silent"
        writer_model.turns.append(answer(f'{{"action":"{action}","reason":"My judgment."}}'))
    general_model.turns.extend([answer("General answers."), answer("Team consensus.")])
    writer_model.turns.extend([answer("Writer answers."), answer("Writer contributes to the team.")])
    initial = text | {"body": "Please start.", "m.mentions": {"user_ids": [primary.bot.matrix_id.full_id]}}
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        for observer in observers:
            if observer is not primary:
                await _dispatch_room_message(observer, _SOURCE, 4, initial)
                await drain_coalescing(observer.bot)
        await _dispatch_room_message(primary, _SOURCE, 4, initial)
        await drain_coalescing(primary.bot)
        if after_output:
            original = await primary.reply()
            final = _last_edit(primary, original.event_id)
            assert _completed_run_metadata(final)["ended_for"] == "steer"
            assert "Looking." in final["body"]
        else:
            assert delivery is not None
            await delivery
            assert (await primary.reply()).state is rl.ReplyState.GONE
        if case == "steward-after-stop":
            await receive(steward)
        await drain_coalescing(steward.bot)
        routes = _published_routes(steward)
        await _deliver_routes(routes, steward, general, writer, timestamp=6)
        for observer in observers:
            dispatcher = observer.bot._journal_dispatcher
            await drain_coalescing(observer.bot)
            if retry := dispatcher._worker._room_retries.get(_ROOM):
                await retry.task
                await dispatcher.drain_once()
                await drain_coalescing(observer.bot)

    replies = set()
    sources = [_STEER, *(f"$route{i}" for i in range(len(routes)))]
    for observer in observers:
        principal = observer.bot.journal_principal()
        for source_id in sources:
            if reply := await principal.replies.for_sources((source_id,)):
                assert reply.terminal
                if reply.state is rl.ReplyState.COMPLETED:
                    replies.add((observer.bot.agent_name, reply.reply_id))
    expected = {
        "adaptive-writer-joins": ["general", "writer"],
        "numbered-answer": ["general", "writer"],
        "steward-after-stop": ["writer"],
    }.get(case, ["general"])
    assert sorted(name for name, _ in replies) == expected
    if adaptive:
        assert len(writer_model.requests) == writer_judges + (case == "adaptive-writer-joins")
    assert [route[ROUTE_EVENT_TYPE]["entity"] for route in routes] == {
        "steward-first": [_AGENT_ID],
        "steward-after-stop": [_RELAY_SENDER],
    }.get(case, [])
    assert judge.await_count == (case == "steward-after-stop")
    if case == "numbered-answer":
        assert any("Proceed with copper" in body for body in _contents(writer_model.requests[-1]))
    if caption:
        general.bot.client.download.assert_awaited()
    if edited:
        assert any("<![CDATA[1\n\n" in body for body in _contents(general_model.requests[-1]))
    if dm:
        assert any("Team Response" in body for body in general.homeserver.bodies)


@pytest.mark.parametrize("post_tool", [False, True], ids=["first request", "after tool"])
@pytest.mark.usefixtures("tools")
async def test_requester_steer_aborts_uncommitted_request_and_replays_only_its_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    post_tool: bool,
) -> None:
    """Abort a stalled request with usage, preserving the prompt and any accepted tool batch, but no aborted message."""
    batch = calls(tool_call("echo", "call-1", text="hi"), metrics=usage(5, 2))
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": []}, show_tool_calls=False)
    model = turn.models["default"]
    notices, arrive = _arrival(turn, mode=MidTurnMode.STEER)
    closed = asyncio.Event()

    async def stall() -> None:
        arrive()
        try:
            await asyncio.Future[None]()
        finally:
            closed.set()

    stalled = [
        StreamProgress(),
        ModelSelected(SYNTHETIC, "default", Capabilities()),
        UsageReported(usage(41, 3), final=False),
        TextDelta(""),
        ReasoningDelta(""),
        Await(stall),
    ]
    model.turns.extend([*([batch] if post_tool else []), stalled, answer("Carried on.")])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request())

    assert closed.is_set()
    [notice] = notices
    assert notice.stopped_reply
    assert len(model.requests) == 1 + post_tool
    aborted = model.requests[-1]
    [run] = turn.agent_runs()
    assert run.status is RunStatus.completed
    assert _wire(run.messages) == _wire([m for m in aborted.messages if m.role != "system"])
    assert [tool.result for tool in run_tool_executions(run)] == (["echoed hi"] if post_tool else [])
    assert run.metrics is not None
    assert (run.metrics.tokens.input_tokens, run.metrics.tokens.output_tokens) == (
        41 + 5 * post_tool,
        3 + 2 * post_tool,
    )
    requests = run_usage_snapshot(run)["requests"]
    assert isinstance(requests, list)
    assert [entry["metrics"]["input_tokens"] for entry in requests] == ([41, 5] if post_tool else [41])
    reply = await _reply(turn, _SOURCE)
    assert reply.state is rl.ReplyState.GONE
    assert reply.event_id in [call.args[1] for call in turn.bot.client.room_redact.await_args_list]
    assert all(EMPTY_RESPONSE_NOTICE not in body for body in turn.homeserver.bodies)
    assert "error" not in turn.homeserver.statuses
    await _assert_settled(turn, _SOURCE)

    await _dispatch(turn, notice)

    assert len(model.requests) == 2 + post_tool
    follow_up = _wire(model.requests[-1].messages)
    assert follow_up[: len(aborted.messages)] == _wire(aborted.messages)
    marked_prompt = (
        f'Current message:\n<msg event_id="{_STEER}" from="{_REQUESTER}" display_name="User" '
        f'ts="1970-01-01 00:00 UTC"><![CDATA[{_steered_follow_up_prompt(_STEER_TEXT)}]]></msg>'
    )
    assert follow_up[len(aborted.messages) :] == [("user", marked_prompt, None, None)]
    assert _answered_sources(turn) == [_SOURCE, _STEER]
    assert (await _reply(turn, _STEER)).state is rl.ReplyState.COMPLETED
    await _assert_settled(turn, _STEER)


@pytest.mark.parametrize(
    ("mode", "sender"),
    [(MidTurnMode.QUEUE, _REQUESTER), (MidTurnMode.AUTO, _REQUESTER), (MidTurnMode.STEER, "@other:example.org")],
)
async def test_other_waiting_messages_do_not_interrupt_uncommitted_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: MidTurnMode,
    sender: str,
) -> None:
    """Queue, Auto and another person's Steer do not invoke the judge or abort a pre-output request."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": [], "judge": [answer(_CANNOT_WAIT)]}, judge=True)
    notices, arrive = _arrival(turn, mode=mode, sender=sender)
    arrived, release = asyncio.Event(), asyncio.Event()

    async def stall() -> None:
        arrive()
        arrived.set()
        await release.wait()

    turn.models["default"].turns.append([Await(stall), *answer("Finished normally.")])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as group:
        pending = group.create_task(turn.runner.generate_response(_first_request()))
        await arrived.wait()
        done, _ = await asyncio.wait({pending}, timeout=0.05)
        assert not done
        release.set()

    [notice] = notices
    assert not notice.stopped_reply
    notice.release()
    assert turn.models["judge"].requests == []
    assert turn.homeserver.bodies[-1] == "Finished normally."
    await _assert_settled(turn, _SOURCE)


async def test_team_leader_steered_before_output_has_no_empty_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The team stores its prompt but shows no team header or fallback on a pre-output steer."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": [], "writer-model": [], "checker-model": []})
    notices, arrive = _arrival(turn, mode=MidTurnMode.STEER)

    async def stall() -> None:
        arrive()
        await asyncio.Future[None]()

    turn.models["default"].turns.append([Await(stall)])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await _team_reply(turn, _first_request())

    [notice] = notices
    assert notice.stopped_reply
    notice.release()
    [run] = turn.team_runs()
    assert run.status is RunStatus.completed
    assert [m.role for m in run.messages] == ["user"]
    assert (await _reply(turn, _SOURCE)).state is rl.ReplyState.GONE
    assert set(turn.homeserver.bodies) == {"🤝 Team Response: Thinking..."}
    assert all(NO_TEAM_RESPONSE not in body for body in turn.homeserver.bodies)


@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "whole"])
@pytest.mark.parametrize(
    ("mode", "judge", "approval"),
    [
        pytest.param(MidTurnMode.STEER, None, False, id="steer-no-judge"),
        pytest.param(MidTurnMode.STEER, [answer(_WAIT)], False, id="steer-judge"),
        pytest.param(MidTurnMode.AUTO, [answer(_CANNOT_WAIT)], False, id="auto-cannot-wait"),
        pytest.param(MidTurnMode.STEER, None, True, id="approval-resume"),
    ],
)
async def test_steer_finishes_old_reply_and_followup_replays_its_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: type[_Tools],
    mode: MidTurnMode,
    judge: list[list[ScriptStep]] | None,
    approval: bool,
    streaming: bool,
) -> None:
    """The reply ends after its tool batch as it stands; the message's own reply carries on from the stored run.

    The cut-off run stores its calls and results completed, with no notice or summary and no further request, and the
    follow-up's first request extends that run's last request whole, so a prompt cache reuses it. The follow-up reads
    the message once and then the carry-on line. An explicit Steer is never judged; a judge's "cannot wait" ends the
    reply the same way. An approval resume that owns the reply ends at its approved batch.
    """
    scripts = {
        "default": [[ReasoningDelta(_THINKING), *calls(tool_call("echo", "call-1", text="hi"))], answer("Carried on.")],
        **({"judge": judge} if judge is not None else {}),
    }
    turn = await _flow(tmp_path, monkeypatch, scripts=scripts, judge=judge is not None, streaming=streaming)
    notices = _queue_while_tool_runs(turn, tools, mode=mode)

    if approval:
        _require_echo_approval(turn)
        await _respond_auto_approved(turn, _first_request())
    else:
        await turn.runner.generate_response(_first_request())
    [notice] = notices
    assert notice.stopped_reply

    # The old reply finished as it stood, completed, in its own event, with its completed tool call.
    old_reply = await _reply(turn, _SOURCE)
    assert old_reply.state is rl.ReplyState.COMPLETED
    assert old_reply.event_id == "$sent0"
    final = _last_edit(turn, old_reply.event_id)
    _assert_steered(final, show_reasoning=streaming and not approval)
    assert [(e["tool_name"], e["type"], e["result_preview"]) for e in _trace_events(final)] == [
        ("echo", "tool_call_completed", "echoed hi"),
    ]
    model = turn.models["default"]
    assert len(model.requests) == 1
    [cut_off] = turn.agent_runs()
    assert cut_off.status is RunStatus.completed

    await _dispatch(turn, notice, mode=mode)

    # Each turn made one request: no summary, no empty-response retry, no continuation attempt.
    first, follow_up = model.requests
    if judge is not None:
        assert len(turn.models["judge"].requests) == (1 if mode is MidTurnMode.AUTO else 0)
    old_run, new_run = turn.agent_runs()
    assert old_run.run_id == cut_off.run_id != new_run.run_id
    assert (old_run.status, new_run.status) == (RunStatus.completed, RunStatus.completed)
    # The cut-off run stores what its request sent, turn context included, then its call and result: no notice, no
    # summary, and no stop flag, which would drop that context for a model switch's continuation to send again.
    sent = [(m.role, m.content) for m in first.messages if m.role != "system"]
    assert [(m.role, m.content) for m in old_run.messages] == [*sent, ("assistant", None), ("tool", "echoed hi")]
    assert not any(tool.stop_after_call for tool in run_tool_executions(old_run))
    assert not any(m.stop_after_tool_call for m in old_run.messages)
    # The follow-up's request extends the cut-off run's last request whole, then the call and result, then the message.
    *replayed, prompt = follow_up.messages[len(first.messages) :]
    assert _wire(follow_up.messages)[: len(first.messages)] == _wire(first.messages)
    assert _wire(replayed) == _wire(old_run.messages[-2:])
    assert prompt.role == "user"
    text = str(prompt.content)
    assert sum(content.count(_STEER_TEXT) for content in _contents(follow_up)) == 1
    assert sum(content.count(_STEER_CONTINUATION_LINE) for content in _contents(follow_up)) == 1
    assert text.index(_STEER_TEXT) < text.index(_STEER_CONTINUATION_LINE)

    # Two replies, each answering its own message, each source settled once by its own completed turn.
    new_reply = await _reply(turn, _STEER)
    assert new_reply.reply_id != old_reply.reply_id
    assert new_reply.state is rl.ReplyState.COMPLETED
    assert new_reply.event_id is not None
    assert new_reply.event_id != old_reply.event_id
    assert _answered_sources(turn) == [_SOURCE, _STEER]
    assert "ended_for" not in _completed_run_metadata(_last_edit(turn, new_reply.event_id))
    await _assert_settled(turn, _SOURCE)
    await _assert_settled(turn, _STEER)


async def test_removing_mention_after_steer_stops_reply_keeps_continuation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: type[_Tools],
) -> None:
    """An edit after delivery removes the live address, not the reason the follow-up must carry on."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": [_FIRST_BATCH, answer("Carried on.")]})
    notices = _queue_while_tool_runs(turn, tools, mode=MidTurnMode.STEER)
    edited = "Also print the time"
    edits: list[str] = []

    @hook("message:after_response")
    async def remove_mention(ctx: AfterResponseContext) -> None:
        if ctx.result.envelope.source_event_id == _SOURCE:
            [notice] = notices
            target = _target(reply_to_event_id=_STEER)
            notice.update(replace(_envelope(target, source_event_id=_STEER), body=edited), mentions_nobody=True)
            edits.append(edited)

    turn.activate_plugin("edit-steer", [remove_mention])
    await turn.runner.generate_response(_first_request())
    first = await _reply(turn, _SOURCE)
    assert _completed_run_metadata(_last_edit(turn, first.event_id))["ended_for"] == "steer"
    assert edits == [edited]
    [notice] = notices
    await _dispatch(turn, notice, body=edited)
    _, follow_up = turn.models["default"].requests
    assert any(edited in text for text in _contents(follow_up))
    assert any(_STEER_CONTINUATION_LINE in text for text in _contents(follow_up))


async def test_team_leader_steer_ends_its_run_and_the_team_followup_replays_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A team leader owns its reply: it ends after its members' batch, and the team's next reply replays its run.

    The Steer arrives while a member works. The member finishes; the leader records the batch and ends without its
    consensus request. Its run is stored in the team's shared scope, not the agent's or a member's, and the team's
    follow-up extends the leader's last request whole.
    """
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={
            "default": [
                calls(tool_call("delegate_task_to_members", "call-all", task="One fact")),
                answer("Team carried on."),
            ],
            "writer-model": [],
            "checker-model": [answer("Checker fact.")],
        },
    )
    notices, arrive = _arrival(turn, mode=MidTurnMode.STEER)

    async def arrive_while_member_works() -> None:
        arrive()

    turn.models["writer-model"].turns.append([Await(arrive_while_member_works), *answer("Writer fact.")])

    await _team_reply(turn, _first_request())
    [notice] = notices
    assert notice.stopped_reply
    leader = turn.models["default"]
    assert len(leader.requests) == 1
    old_reply = await _reply(turn, _SOURCE)
    assert old_reply.state is rl.ReplyState.COMPLETED
    assert old_reply.event_id is not None
    _assert_steered(_last_edit(turn, old_reply.event_id))

    await _admit(turn)
    await turn.bot._turn_store.record_pending_turn(
        turn.bot._turn_store.attach_response_context(
            TurnRecord.create([_STEER], requester_id=_REQUESTER),
            history_scope=_team_scope(turn),
            conversation_target=_target(reply_to_event_id=_STEER),
        ),
    )
    follow_up_request = replace(
        _plain_request(_target(reply_to_event_id=_STEER), source_event_id=_STEER),
        prompt=_STEER_TEXT,
        # The marked prompt the payload preparer builds for a message that stopped the reply.
        model_prompt=_steered_follow_up_prompt(_STEER_TEXT),
    )
    await _team_reply(turn, follow_up_request)

    first, follow_up = leader.requests
    assert _wire(follow_up.messages)[: len(first.messages)] == _wire(first.messages)
    assistant, result, prompt = follow_up.messages[len(first.messages) :]
    assert [call["id"] for call in assistant.tool_calls or ()] == ["call-all"]
    assert (result.role, result.tool_call_id) == ("tool", "call-all")
    assert "Writer fact." in str(result.content)
    assert "Checker fact." in str(result.content)
    assert str(prompt.content).count(_STEER_CONTINUATION_LINE) == 1
    # The members answered once, for the cut-off run only.
    assert [len(turn.models[name].requests) for name in ("writer-model", "checker-model")] == [1, 1]
    old_run, new_run = [run for run in turn.team_runs() if run.parent_run_id is None]
    assert (old_run.status, new_run.status) == (RunStatus.completed, RunStatus.completed)
    assert old_run.messages[-1].role == "tool"
    assert not any(QUEUED_MESSAGE_NOTICE_TEXT in str(m.content) for m in old_run.messages)
    assert not any(tool.stop_after_call for tool in run_tool_executions(old_run))
    assert turn.agent_runs() == []
    new_reply = await _reply(turn, _STEER)
    assert new_reply.state is rl.ReplyState.COMPLETED
    assert _answered_sources(turn) == [_SOURCE, _STEER]


@pytest.mark.parametrize(
    ("mode", "judge"),
    [
        # A judge that answers nothing usable is no verdict: the reply pauses with the notice, as without a judge.
        pytest.param(MidTurnMode.AUTO, [answer("I am not sure.")], id="auto-failed-judgment"),
        # Queue never asks the judge, which would have said the reply cannot wait.
        pytest.param(MidTurnMode.QUEUE, [answer(_CANNOT_WAIT)], id="queue"),
    ],
)
async def test_auto_failure_and_queue_keep_distinct_request_traces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: type[_Tools],
    mode: MidTurnMode,
    judge: list[list[ScriptStep]],
) -> None:
    """A failed judgment pauses the reply with the notice-bearing summary request; Queue lets the reply finish.

    Neither stopped the reply for the message, so its own turn is an ordinary one: participation is not bypassed
    and the model reads no carry-on line.
    """
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={"default": [_FIRST_BATCH, answer("Wrapped up."), answer("Answered.")], "judge": judge},
        judge=True,
    )
    notices = _queue_while_tool_runs(turn, tools, mode=mode)

    await turn.runner.generate_response(_first_request())
    [notice] = notices
    model = turn.models["default"]
    _first, last = model.requests
    noticed = QUEUED_MESSAGE_NOTICE_TEXT in _contents(last)
    assert noticed is (mode is MidTurnMode.AUTO)
    assert len(turn.models["judge"].requests) == (1 if mode is MidTurnMode.AUTO else 0)
    [run] = turn.agent_runs()
    assert run.status is RunStatus.completed
    assert run.messages[-1].content == "Wrapped up."
    assert (await _reply(turn, _SOURCE)).state is rl.ReplyState.COMPLETED
    # What the dispatcher forwards as the follow-up's bypass, and the payload preparer as its carry-on line.
    assert not notice.stopped_reply

    await _dispatch(turn, notice, mode=mode)

    follow_up = model.requests[-1]
    assert len(model.requests) == 3
    assert not any(_STEER_CONTINUATION_LINE in content for content in _contents(follow_up))
    assert sum(content.count(_STEER_TEXT) for content in _contents(follow_up)) == 1
    assert (await _reply(turn, _STEER)).state is rl.ReplyState.COMPLETED
    await _assert_settled(turn, _STEER)


async def _restart(turn: _Turn, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, script: list[ScriptStep]) -> _Turn:
    """Start a new bot on the same storage and homeserver, as a process restart does; its model plays ``script``."""
    bot = _new_bot(tmp_path)
    bot.config.agents["general"].thread_mode = "room"
    bot.config.agents["general"].tools = [_TOOL]
    await bot._reply_runtime.start()
    model = ScriptedModel([script])
    install_model_providers(monkeypatch, {"default": model})
    bot.client.room_send = AsyncMock(side_effect=turn.homeserver.room_send)
    bot.client.get_presence = turn.bot.client.get_presence
    return replace(
        turn,
        bot=bot,
        runner=unwrap_extracted_collaborator(bot._response_runner),
        models={"default": model},
    )


async def test_restart_after_old_completion_replays_only_unanswered_followup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: type[_Tools],
) -> None:
    """After a restart, the stopped reply's message stays answered and the Steer gets one reply of its own.

    The process stops after the old reply completed and while the Steer still waits. The restarted bot dispatches
    both messages again: the old one is not answered again and its event is not rewritten, and the Steer, whose
    in-memory reservation went with the process, is answered once as an ordinary message that replays the old run.
    """
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": [_FIRST_BATCH]})
    notices = _queue_while_tool_runs(turn, tools, mode=MidTurnMode.STEER)
    await turn.runner.generate_response(_first_request())
    assert notices[0].stopped_reply
    await _admit(turn)
    old_reply = await _reply(turn, _SOURCE)
    assert old_reply.state is rl.ReplyState.COMPLETED
    written_before = len(turn.homeserver.writes)

    restarted = await _restart(turn, monkeypatch, tmp_path, answer("Carried on."))
    await _dispatch(restarted, None, event_id=_SOURCE, body="hello")
    await _dispatch(restarted, None)

    [request] = restarted.models["default"].requests
    assert ("tool", "echoed hi") in [(m.role, m.content) for m in request.messages]
    assert sum(content.count(_STEER_TEXT) for content in _contents(request)) == 1
    after = turn.homeserver.writes[written_before:]
    assert not any(content.get("m.relates_to", {}).get("event_id") == old_reply.event_id for content in after)
    assert _answered_sources(turn) == [_SOURCE, _STEER]
    assert (await _reply(restarted, _SOURCE)).event_id == old_reply.event_id
    new_reply = await _reply(restarted, _STEER)
    assert new_reply.state is rl.ReplyState.COMPLETED
    assert _last_edit(turn, new_reply.event_id)[STREAM_STATUS_KEY] == "completed"
    await _assert_settled(restarted, _SOURCE)
    await _assert_settled(restarted, _STEER)


async def test_hidden_tool_only_steer_has_no_failed_or_stuck_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: type[_Tools],
) -> None:
    """A Steer that ends a reply which showed nothing but its placeholder removes it, with no failure note.

    The reply wrote no text and hid its tool calls, so it had nothing to show. Its run is stored completed with its
    call and result, its message counts as answered, and the Steer's reply answers as usual.
    """
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi")), answer("Carried on.")]},
        show_tool_calls=False,
    )
    notices = _queue_while_tool_runs(turn, tools, mode=MidTurnMode.STEER)

    await turn.runner.generate_response(_first_request())

    assert notices[0].stopped_reply
    # One request: a tool-only run is not empty, so nothing retries it.
    assert len(turn.models["default"].requests) == 1
    [run] = turn.agent_runs()
    assert run.status is RunStatus.completed
    assert [(m.role, m.content) for m in run.messages[1:]] == [("assistant", None), ("tool", "echoed hi")]
    old_reply = await _reply(turn, _SOURCE)
    assert old_reply.event_id == "$sent0"
    assert set(turn.homeserver.bodies) == {"Thinking..."}
    assert "error" not in turn.homeserver.statuses
    # The reply is gone: its placeholder is redacted, with no failure note ever written.
    assert old_reply.state is rl.ReplyState.GONE
    assert old_reply.event_id in [call.args[1] for call in turn.bot.client.room_redact.await_args_list]
    await _assert_settled(turn, _SOURCE)

    await _dispatch(turn, notices[0])

    new_reply = await _reply(turn, _STEER)
    assert new_reply.state is rl.ReplyState.COMPLETED
    assert turn.homeserver.bodies[-1] == "Carried on."
    assert _last_edit(turn, new_reply.event_id)[STREAM_STATUS_KEY] == "completed"
    await _assert_settled(turn, _STEER)


async def test_hidden_tool_only_steer_whose_progress_edits_failed_still_removes_its_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: type[_Tools],
) -> None:
    """Refused progress edits do not fail a reply (#4067), so a Steer still removes one that had nothing to show."""
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi"))]},
        show_tool_calls=False,
    )
    notices, tools.during = _arrival(turn, mode=MidTurnMode.STEER)
    # Every progress edit fails, whether it lands before or after the Steer arrives: which comes first is a race.
    turn.homeserver.refuse_streaming_text = "Thinking..."

    await turn.runner.generate_response(_first_request())

    assert notices[0].stopped_reply
    old_reply = await _reply(turn, _SOURCE)
    assert old_reply.state is rl.ReplyState.GONE
    assert old_reply.event_id in [call.args[1] for call in turn.bot.client.room_redact.await_args_list]
    assert "error" not in turn.homeserver.statuses


@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "whole"])
async def test_hidden_tool_only_steer_of_a_person_approved_resume_ends_with_its_completion_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: type[_Tools],
    streaming: bool,
) -> None:
    """Pins the accepted exception: a Steer that ends an approval resume with nothing to show keeps its completion text.

    A reply an approval holds ends only through an acknowledged FINAL, so its message is not removed as an ordinary
    turn's placeholder is: it completes with the text every tool-only approval resume shows, never a failure note.
    Its run is stored completed with its call and result, its source settles, and the Steer's reply carries on once.
    """
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi")), answer("Carried on.")]},
        show_tool_calls=False,
        streaming=streaming,
    )
    notices = _queue_while_tool_runs(turn, tools, mode=MidTurnMode.STEER)

    await _respond_person_approved(turn, _first_request())

    [notice] = notices
    assert notice.stopped_reply
    model = turn.models["default"]
    # One request: the Steer ended the resumed run after its approved call, so nothing asked the model again.
    assert len(model.requests) == 1
    [run] = turn.agent_runs()
    assert run.status is RunStatus.completed
    assert [(m.role, m.content) for m in run.messages if m.role in {"assistant", "tool"}] == [
        ("assistant", None),
        ("tool", "echoed hi"),
    ]
    old_reply = await _reply(turn, _SOURCE)
    assert old_reply.state is rl.ReplyState.COMPLETED
    assert old_reply.event_id == "$sent0"
    assert old_reply.event_id not in [call.args[1] for call in turn.bot.client.room_redact.await_args_list]
    assert set(turn.homeserver.bodies) == {"Thinking...", _APPROVAL_WAIT, _APPROVAL_FALLBACK}
    assert turn.homeserver.bodies[-1] == _APPROVAL_FALLBACK
    _assert_steered(_last_edit(turn, old_reply.event_id))
    assert "error" not in turn.homeserver.statuses
    assert await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE) is None
    await _assert_settled(turn, _SOURCE)

    await _dispatch(turn, notice)

    # The follow-up replies once, to the Steer, with the cut-off run's call and result and one carry-on line.
    _first, follow_up = model.requests
    assert [(m.role, m.content) for m in follow_up.messages if m.role == "tool"] == [("tool", "echoed hi")]
    text = str(follow_up.messages[-1].content)
    assert sum(content.count(_STEER_TEXT) for content in _contents(follow_up)) == 1
    assert sum(content.count(_STEER_CONTINUATION_LINE) for content in _contents(follow_up)) == 1
    assert text.index(_STEER_TEXT) < text.index(_STEER_CONTINUATION_LINE)
    new_reply = await _reply(turn, _STEER)
    assert new_reply.reply_id != old_reply.reply_id
    assert new_reply.state is rl.ReplyState.COMPLETED
    assert _answered_sources(turn) == [_SOURCE, _STEER]
    assert turn.homeserver.bodies[-1] == "Carried on."
    assert _last_edit(turn, new_reply.event_id)[STREAM_STATUS_KEY] == "completed"
    assert "error" not in turn.homeserver.statuses
    assert len(turn.agent_runs()) == 2
    await _assert_settled(turn, _STEER)


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("case", ["away", "local", "other", "edit-away", "edit-local"])
async def test_marked_media_off_room_address_survives_approval_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: type[_Tools],
    case: str,
) -> None:
    """Bind the approved reply without promoting a send addressed away to a direct Steer."""
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={
            "default": [calls(tool_call("echo", "call-1", text="hi")), answer("Finished."), answer("Photo.")],
            "judge": [answer(_WAIT)],
        },
        judge=True,
        show_tool_calls=False,
    )
    sender = "@other:localhost" if case == "other" else _REQUESTER
    room = _research_room(turn, joined=False)
    if sender != _REQUESTER:
        room.add_member(sender, "Other", None)
    for name in ("general", "research"):
        turn.bot.config.agents[name].access = ResponderAccessConfig(
            users=sorted({_REQUESTER, sender}),
            current_room_members=False,
        )
    turn.bot.config.rooms[_ROOM] = RoomConfig(reply_mode="auto")
    turn.bot.client.rooms[_ROOM] = room
    _serve_photo(turn)
    await turn.bot._take_over_replies()
    coordinator = turn.runner.lifecycle_coordinator
    conversation = coordinator._conversation_for(_target())
    snapshots: list[tuple[str, ...]] = []
    tools.during = lambda: snapshots.append(tuple(m.event_id for m in conversation.interrupting_snapshot()))
    mark = {"id": "photos", "more": True}
    photo = {"msgtype": "m.image", "body": "photo.png", "url": "mxc://localhost/photo"}
    here = photo | {SUBMISSION_CONTENT_KEY: mark, MID_TURN_MODE_KEY: "queue"}
    away = here | {"m.mentions": {"user_ids": [_RESEARCH_ID]}}
    close_mark = {SUBMISSION_CONTENT_KEY: mark | {"more": False}, MID_TURN_MODE_KEY: "steer"}
    edits = case.startswith("edit-")
    caption = {"msgtype": "m.text", "body": "Look at the photo"} | close_mark

    async def arrive() -> None:
        assert coordinator.approval_holds(_ROOM, None)
        assert conversation.active_requester_id is None
        opener = here if edits or case == "local" else away
        close = caption if edits else photo | close_mark
        if case == "edit-local":
            close = close | {"m.mentions": {"user_ids": [_RESEARCH_ID]}}
        await _dispatch_room_message(turn, "$first", 2, opener, sender=sender, kind=EventKind.MEDIA)
        await _dispatch_room_message(
            turn,
            "$last",
            3,
            close,
            sender=sender,
            kind=EventKind.MESSAGE if edits else EventKind.MEDIA,
        )
        gate = turn.bot._coalescing_gate
        while gate.lanes.has_pending_source_event("$last"):  # noqa: ASYNC110 - wait for the real notice publication
            await asyncio.sleep(0.001)
        assert [message.event_id for message in conversation.interrupting_snapshot()] == ["$last"]
        if edits:
            edited = caption | {"m.mentions": {"user_ids": [_RESEARCH_ID if case == "edit-away" else _AGENT_ID]}}
            await _dispatch_room_message(
                turn,
                "$edit",
                4,
                edited
                | {
                    "m.new_content": edited,
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$last"},
                },
            )

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await _respond_person_approved(turn, _first_request(), during_pause=arrive)
        await drain_coalescing(turn.bot)
    final = _last_edit(turn, (await _reply(turn, _SOURCE)).event_id)
    steers = case in {"local", "edit-local"}
    assert _completed_run_metadata(final).get("ended_for") == ("steer" if steers else None)
    assert snapshots == [("$last",) if steers or case == "other" else ()]
    assert [_current_images(request) for request in turn.models["default"].requests] == [
        *([[]] if steers else [[], []]),
        [image_bytes()] * (1 if edits else 2),
    ]


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "whole"])
async def test_hidden_tool_only_steer_of_the_attempt_after_a_resume_ends_with_its_completion_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    """A Steer that ends the attempt a resumed run's model switch started keeps the approval's completion text too."""
    switch = tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi")), calls(switch)], "alternate": []},
        show_tool_calls=False,
        streaming=streaming,
    )
    agent = turn.bot.config.agents["general"]
    # A model switch needs a thread.
    agent.thread_mode = "thread"
    agent.tools = [_TOOL, "thread_model"]
    turn.bot.config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
    notices, arrive = _arrival(turn, mode=MidTurnMode.STEER, thread_id="$thread")

    async def stall() -> None:
        arrive()
        await asyncio.Future[None]()

    fresh = turn.models["alternate"]
    fresh.turns.append([Await(stall)])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await _respond_auto_approved(turn, _first_request(thread_id="$thread"))

    [notice] = notices
    assert notice.stopped_reply
    notice.release()
    assert (len(turn.models["default"].requests), len(fresh.requests)) == (2, 1)
    assert turn.homeserver.bodies[-1] == _APPROVAL_FALLBACK
    old_reply = await _reply(turn, _SOURCE)
    assert old_reply.state is rl.ReplyState.COMPLETED
    _assert_steered(_last_edit(turn, old_reply.event_id))
    assert "error" not in turn.homeserver.statuses
    assert await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE) is None
    await _assert_settled(turn, _SOURCE)


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize("show_tool_calls", [False, True], ids=["empty document", "visible trace"])
async def test_steer_of_stalled_team_approval_resume_completes_without_empty_team_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    show_tool_calls: bool,
) -> None:
    """An approved member's batch finishes, then Steer ends the resumed leader's stalled request before any prose."""
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={
            "default": [calls(tool_call("delegate_task_to_members", "call-all", task="Check the marker"))],
            "writer-model": [calls(tool_call("echo", "call-1", text="hi")), answer("")],
            "checker-model": [answer("")],
        },
        show_tool_calls=show_tool_calls,
    )
    turn.bot.config.agents["writer"].tools = [_TOOL]
    notices, arrive = _arrival(turn, mode=MidTurnMode.STEER)

    async def stall() -> None:
        arrive()
        await asyncio.Future[None]()

    leader = turn.models["default"]
    leader.turns.append([Await(stall)])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await _respond_auto_approved(turn, _first_request(), team=True)

    [notice] = notices
    assert notice.stopped_reply
    notice.release()
    assert len(leader.requests) == 2
    old_reply = await _reply(turn, _SOURCE)
    assert old_reply.state is rl.ReplyState.COMPLETED
    assert old_reply.event_id is not None
    final = _last_edit(turn, old_reply.event_id)
    _assert_steered(final)
    assert all(NO_TEAM_RESPONSE not in body for body in turn.homeserver.bodies)
    if show_tool_calls:
        assert _APPROVAL_FALLBACK not in turn.homeserver.bodies[-1]
        assert "🔧 `echo`" in turn.homeserver.bodies[-1]
        assert {entry["tool_name"] for entry in _trace_events(final)} == {"echo", "delegate_task_to_members"}
    else:
        assert turn.homeserver.bodies[-1] == _APPROVAL_FALLBACK
    assert await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE) is None
    await _assert_settled(turn, _SOURCE)


@pytest.mark.parametrize(
    ("steer_sender", "steers_directly"),
    [(_REQUESTER, True), ("@other:localhost", False)],
    ids=["requester", "other-user"],
)
async def test_job_follow_up_turn_steers_for_its_requester_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: type[_Tools],
    steer_sender: str,
    *,
    steers_directly: bool,
) -> None:
    """A running job follow-up binds its human requester, while other users' Steer falls back to Auto."""
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={"default": [_FIRST_BATCH, answer("Paused for follow-up.")]},
    )
    base = _first_request()
    envelope = replace(
        follow_up_envelope(
            ConversationKey(
                recipient="general",
                room_id=_ROOM,
                thread_id=None,
                requester_id=_REQUESTER,
                silent=False,
            ),
            follow_up_id=_SOURCE,
            sender_id=_AGENT_ID,
            prompt="Background job finished.",
        ),
        target=base.response_envelope.target,
    )
    request = replace(base, response_envelope=envelope)
    seen_active_requester: list[str | None] = []
    notices: list[QueuedHumanNoticeReservation] = []

    def arrive() -> None:
        if notices:
            return
        queue = turn.runner.lifecycle_coordinator._conversation_for(base.response_envelope.target)
        seen_active_requester.append(queue.active_requester_id)
        target = _target(reply_to_event_id=_STEER)
        steer_envelope = replace(
            _envelope(target, source_event_id=_STEER),
            body=_STEER_TEXT,
            origin=message_origin(sender_id=steer_sender, requester_id=steer_sender),
        )
        notice = turn.runner.lifecycle_coordinator.reserve_waiting_human_message(
            target=target,
            response_envelope=steer_envelope,
            mode=MidTurnMode.STEER,
        )
        assert notice is not None
        notices.append(notice)

    tools.during = arrive
    await turn.runner.generate_response(request)

    assert seen_active_requester == [_REQUESTER]
    [notice] = notices
    assert notice.stopped_reply is steers_directly
    model = turn.models["default"]
    if steers_directly:
        assert len(model.requests) == 1
        assert not any(QUEUED_MESSAGE_NOTICE_TEXT in str(m.content) for m in model.requests[-1].messages)
    else:
        assert len(model.requests) == 2
        assert any(QUEUED_MESSAGE_NOTICE_TEXT in str(m.content) for m in model.requests[-1].messages)
    notice.release()


@pytest.mark.parametrize(
    "case",
    ["owner", "silent", "approval", "other-judged", "other-unjudged", "no-owner", "bot", "invalid", "queue", "auto"],
)
async def test_scheduled_fire_steers_for_its_human_requester_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: type[_Tools],
    case: str,
) -> None:
    """A schedule binds its stamped human for direct Steer without changing its unjudgeable queue fallback."""
    steers = case in {"owner", "silent", "approval"}
    judge = case in {"owner", "other-judged", "queue", "auto"}
    mode = {"queue": MidTurnMode.QUEUE, "auto": MidTurnMode.AUTO}.get(case, MidTurnMode.STEER)
    first_batch = calls(tool_call("echo", "call-1", text="hi")) if case == "approval" else _FIRST_BATCH
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={"default": [first_batch, answer("Carried on." if steers else "Finished.")], "judge": []},
        show_tool_calls=case != "approval",
        judge=judge,
    )
    requester = {"no-owner": None, "bot": "@bridge_bot:localhost", "invalid": "not-a-matrix-id"}.get(case, _REQUESTER)
    if case == "bot":
        assert requester is not None
        turn.bot.config.bot_accounts = [requester]
    validator = turn.bot._ingress_validator
    source_kind = SILENT_SCHEDULE_SOURCE_KIND if case == "silent" else SCHEDULED_SOURCE_KIND
    origin = validator.classify_source(
        _AGENT_ID,
        {"content": {SOURCE_KIND_KEY: source_kind, ORIGINAL_SENDER_KEY: requester}},
        room_id=_ROOM,
    ).origin
    assert origin.intent is TurnIntent.SCHEDULED_FIRE
    assert origin.requester_id == (requester or _AGENT_ID)
    assert origin.silent == (case == "silent")
    base = _first_request()
    request = replace(base, response_envelope=replace(base.response_envelope, origin=origin))
    sender = "@other:localhost" if case.startswith("other-") else requester or _REQUESTER
    notices: list[QueuedHumanNoticeReservation] = []
    snapshots: list[tuple[str | None, tuple[dict[str, str], ...]]] = []

    def arrive() -> None:
        if notices:
            return
        target = _target(reply_to_event_id=_STEER)
        envelope = replace(
            _envelope(target, source_event_id=_STEER),
            body=_STEER_TEXT,
            origin=validator.classify_source(sender, {}, room_id=_ROOM).origin,
        )
        coordinator = turn.runner.lifecycle_coordinator
        notice = coordinator.reserve_waiting_human_message(
            target=target,
            response_envelope=envelope,
            mode=mode,
            mentions_nobody=True,
        )
        assert notice is not None
        notices.append(notice)
        conversation = coordinator._conversation_for(target)
        assert not judge or (
            (gate := conversation.mid_turn_gate) is not None and gate.requester_id is None and gate.active_text is None
        )
        snapshots.append((conversation.active_requester_id, conversation.pending_mid_turn_snapshot()))

    tools.during = arrive
    if case == "approval":
        await _respond_person_approved(turn, request)
    else:
        await turn.runner.generate_response(request)

    [notice] = notices
    active = None if case in {"no-owner", "bot", "invalid"} else _REQUESTER
    assert snapshots == [(active, ({"event_id": _STEER, "state": "steering" if steers else "queued"},))]
    assert notice.stopped_reply is steers
    assert turn.models["judge"].requests == []
    model = turn.models["default"]
    assert len(model.requests) == (1 if steers else 2)
    wraps_up = not steers and mode is not MidTurnMode.QUEUE
    assert any(QUEUED_MESSAGE_NOTICE_TEXT in text for text in _contents(model.requests[-1])) is wraps_up
    if case == "owner":
        await _assert_scheduled_steer_handoff(turn, notice)
    else:
        notice.release()


async def _assert_scheduled_steer_handoff(turn: _Turn, notice: QueuedHumanNoticeReservation) -> None:
    old_reply = await _reply(turn, _SOURCE)
    assert old_reply.state is rl.ReplyState.COMPLETED
    final = _last_edit(turn, old_reply.event_id)
    _assert_steered(final)
    assert [(entry["type"], entry["result_preview"]) for entry in _trace_events(final)] == [
        ("tool_call_completed", "echoed hi"),
    ]
    [run] = turn.agent_runs()
    assert run.status is RunStatus.completed
    await _dispatch(turn, notice)
    model = turn.models["default"]
    assert len(model.requests) == 2
    for text in (_STEER_TEXT, _STEER_CONTINUATION_LINE):
        assert sum(content.count(text) for content in _contents(model.requests[-1])) == 1
    assert _answered_sources(turn) == [_SOURCE, _STEER]
    await _assert_settled(turn, _SOURCE)
    await _assert_settled(turn, _STEER)


async def test_steer_carries_a_persistent_goal_into_the_next_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: type[_Tools],
) -> None:
    """A real mid-batch steer yields without completion and the new reply owns the same goal."""
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={
            "default": [
                calls(tool_call("echo", "first", text="checking")),
                calls(tool_call("wait_goal", "park", reason="awaiting an external event")),
                answer("Standing by."),
            ],
        },
    )
    notices = _queue_while_tool_runs(turn, tools, mode=MidTurnMode.STEER)
    first = replace(_first_request(), prompt="/goal check deployment", disposition=SourceDisposition.GOAL)
    await turn.runner.generate_response(first)
    [notice] = notices
    assert notice.stopped_reply
    store = turn.bot.journal_principal().goals
    active = await store.get(first.room_id, first.thread_id)
    assert active
    assert active.status == "active"
    await _dispatch(turn, notice, mode=MidTurnMode.STEER)
    waiting = await store.get(first.room_id, first.thread_id)
    assert waiting
    assert waiting.goal_id == active.goal_id
    assert waiting.status == "waiting"
    assert waiting.objective == "check deployment"
    before, after = map(restore_owner_run, turn.agent_runs())
    assert before
    assert after
    assert before.invocation != after.invocation
    assert not before.fulfilled
    assert after.fulfilled
    names = {spec.name for spec in turn.models["default"].requests[1].tools}
    assert {"wait_goal", "complete_goal", "pause_goal"} <= names
    assert "start_goal" not in names


@pytest.mark.parametrize(
    ("fresh", "sender"),
    [
        pytest.param(True, _REQUESTER, id="fresh-steer"),
        pytest.param(False, _REQUESTER, id="pre-wait-steer"),
        pytest.param(True, _BRIDGE_REQUESTER, id="fresh-bridge-steer"),
    ],
)
@pytest.mark.parametrize("show_tool_calls", [False, True], ids=["placeholder", "tool-trace"])
@pytest.mark.usefixtures("tools")
async def test_requester_steer_continues_goal_before_question_is_shown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fresh: bool,
    sender: str,
    show_tool_calls: bool,
) -> None:
    """A clean Steer can hand off an unanswered wait whether the old reply survives or not."""
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={"default": []},
        show_tool_calls=show_tool_calls,
        streaming=not show_tool_calls,
    )
    turn.bot.config.authorization.aliases = {_REQUESTER: [_BRIDGE_REQUESTER]}
    first = replace(_first_request(), prompt="/goal check deployment", disposition=SourceDisposition.GOAL)
    goals = turn.bot.journal_principal().goals
    notices, arrive = _arrival(turn, mode=MidTurnMode.STEER, sender=sender)
    waiting: Goal | None = None
    if not fresh:
        await _admit(turn, sender=sender)

    async def stall() -> None:
        nonlocal waiting
        waiting = await goals.get(first.room_id, first.thread_id)
        assert waiting is not None
        assert waiting.waiting_for_requester
        if fresh:
            await _admit(turn, sender=sender)
        arrive()
        await asyncio.Future[None]()

    model = turn.models["default"]
    model.turns.extend(
        [
            calls(
                tool_call("wait_goal", "ask", reason="Need deployment details", requester_only=True),
                # Progress text is no question: it must not leave the goal waiting for another message.
                content="Looking into it. " if show_tool_calls and not fresh else "",
            ),
            [StreamProgress(), ModelSelected(SYNTHETIC, "default", Capabilities()), Await(stall)],
            calls(tool_call("complete_goal", "done", status="achieved")),
            answer("Checked deployment and printed the date."),
        ],
    )
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(first)

    assert len(model.requests) == 2
    [notice] = notices
    assert notice.stopped_reply
    assert waiting is not None
    old_reply = await _reply(turn, _SOURCE)
    assert waiting.bound_reply_id == old_reply.reply_id
    assert old_reply.state is (rl.ReplyState.COMPLETED if show_tool_calls else rl.ReplyState.GONE)
    if not show_tool_calls:
        assert old_reply.event_id in [call.args[1] for call in turn.bot.client.room_redact.await_args_list]
    assert not await goals.has_requester_reply_after_wait(waiting, (_SOURCE,))
    assert await goals.has_requester_reply_after_wait(waiting, (_STEER,)) is fresh
    handed_off = await goals.get(first.room_id, first.thread_id)
    assert handed_off is not None
    # A message from before the wait cannot answer it, so the goal goes back to work instead of pausing.
    assert (handed_off == waiting) is fresh
    assert handed_off.status == ("waiting" if fresh else "active")
    await _dispatch(turn, notice, sender=sender)

    goal = await goals.get(first.room_id, first.thread_id)
    assert goal is not None
    assert goal.goal_id == waiting.goal_id
    assert (goal.status, goal.outcome, goal.auto_wake_count) == ("completed", "achieved", 0)
    assert goal.bound_reply_id == (await _reply(turn, _STEER)).reply_id


@pytest.mark.parametrize(
    ("fresh", "sender", "relay_during_judgment"),
    [
        pytest.param(False, _REQUESTER, False, id="pre-wait"),
        pytest.param(True, "@other:localhost", False, id="non-requester"),
        pytest.param(True, _REQUESTER, False, id="fresh-requester"),
        pytest.param(True, _BRIDGE_REQUESTER, False, id="fresh-bridge-requester"),
        pytest.param(True, "@other:localhost", True, id="relay-during-judgment"),
    ],
)
@pytest.mark.usefixtures("tools")
async def test_auto_cutoff_only_hands_off_an_unanswered_wait_to_its_requester(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fresh: bool,
    sender: str,
    relay_during_judgment: bool,
) -> None:
    """An Auto cutoff leaves a tool trace, not a question for the requester to answer."""
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={"default": [], "judge": [answer(_CANNOT_WAIT)]},
        judge=True,
        streaming=False,
    )
    turn.bot.config.authorization.aliases = {_REQUESTER: [_BRIDGE_REQUESTER]}
    first = replace(_first_request(), prompt="/goal check deployment", disposition=SourceDisposition.GOAL)
    goals = turn.bot.journal_principal().goals
    notices, arrive = _arrival(turn, mode=MidTurnMode.AUTO, sender=sender)
    relay_notices, arrive_relay = _arrival(turn, mode=MidTurnMode.AUTO, sender=_RELAY_SENDER, event_id=_RELAY_EVENT)

    async def queue() -> None:
        await _admit(turn, sender=sender)
        arrive()

    async def queue_relay() -> None:
        await _admit(turn, _RELAY_EVENT, sender=_RELAY_SENDER)
        arrive_relay()

    wait = calls(tool_call("wait_goal", "ask", reason="Need deployment details", requester_only=True))
    echo = calls(tool_call("echo", "echo", text="Still checking"))
    model = turn.models["default"]
    model.turns.extend([wait, [Await(queue), *echo]] if fresh else [[Await(queue), *wait]])
    handoff = sender in {_REQUESTER, _BRIDGE_REQUESTER}
    if handoff:
        model.turns.append(calls(tool_call("complete_goal", "done", status="achieved")))
    model.turns.append(answer("Checked deployment and printed the date."))
    if relay_during_judgment:
        turn.models["judge"].turns[0] = [Await(queue_relay), *answer(_CANNOT_WAIT)]
        model.turns.append(answer("Noted the relay."))
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(first)

    [notice] = notices
    assert notice.stopped_reply
    if relay_during_judgment:
        [relay_notice] = relay_notices
        assert not relay_notice.stopped_reply
    old_reply = await _reply(turn, _SOURCE)
    assert old_reply.state is rl.ReplyState.COMPLETED
    assert len(model.requests) == (2 if fresh else 1)
    assert len(turn.models["judge"].requests) == 1
    goal = await goals.get(first.room_id, first.thread_id)
    assert goal is not None
    status = ("waiting" if fresh else "active") if handoff else "paused"
    assert (goal.status, goal.waiting_for_requester, goal.bound_reply_id) == (
        status,
        handoff and fresh,
        old_reply.reply_id,
    )
    await _dispatch(turn, notice, mode=MidTurnMode.AUTO, sender=sender)
    if relay_during_judgment:
        await _dispatch(turn, relay_notices[0], mode=MidTurnMode.AUTO, event_id=_RELAY_EVENT, sender=_RELAY_SENDER)
    settled = await goals.get(first.room_id, first.thread_id)
    assert settled is not None
    assert settled.goal_id == goal.goal_id
    if handoff:
        assert (settled.status, settled.outcome, settled.auto_wake_count) == ("completed", "achieved", 0)
        assert settled.bound_reply_id == (await _reply(turn, _STEER)).reply_id
    else:
        assert (settled.status, settled.reason, settled.bound_reply_id) == ("paused", "turn_error", old_reply.reply_id)
