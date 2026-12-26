"""Steer, Queue and Auto across two real turns: the stored run, the finished reply, and the follow-up's request.

The first reply runs through the response runner; the waiting message is reserved as ingress reserves it, while the
reply's tool runs, and then handed to the turn dispatcher with that reservation, as the coalescing gate hands it on
once the reply ends. Both replies answer in one room conversation, so one stored session holds both runs.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom import command_turn_executor
from mindroom import reply_lifecycle as rl
from mindroom.ai_runtime import EMPTY_RESPONSE_NOTICE
from mindroom.approval import manager as approval_manager
from mindroom.approval.card_actions import shutdown_approval_runtime
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.coalescing.batch import active_follow_up_coalescing_key
from mindroom.coalescing.cleanup import ReadyPendingEvent
from mindroom.coalescing.gate import CoalescingGate
from mindroom.commands.handler import handle_command
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, RoomConfig
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.mid_turn import MidTurnConfig
from mindroom.config.models import ModelConfig
from mindroom.config.participation import ParticipationConfig
from mindroom.constants import (
    AGENT_AUTHORED_KEY,
    MID_TURN_MODE_KEY,
    ORIGINAL_SENDER_KEY,
    ROUTER_AGENT_NAME,
    SOURCE_KIND_KEY,
)
from mindroom.conversation_resolver import ConversationResolver
from mindroom.dispatch_handoff import PreparedIngress, prepare_media_ingress
from mindroom.dispatch_source import SCHEDULED_SOURCE_KIND, TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.event_journal import turn_rows
from mindroom.event_journal.models import (
    EventClass,
    EventKind,
    InboundEvent,
)
from mindroom.event_journal.room_claims import COMMAND_CLAIM_PURPOSE
from mindroom.hooks.decorators import hook
from mindroom.hooks.ingress import IngressHookRunner
from mindroom.interactive_models import InteractivePrompt, interactive_prompt_content
from mindroom.llm.provider import Capabilities, ModelSelected, ReasoningDelta, StreamProgress, TextDelta, UsageReported
from mindroom.llm.runs import RunStatus, run_tool_executions
from mindroom.matrix.client_visible_messages import extract_visible_edit_body
from mindroom.matrix.conversation_hydration import ConversationHydrator, ConversationReadError
from mindroom.matrix.conversation_reads import projected_visible_messages
from mindroom.matrix.event_info import reply_to_event_id_from_content
from mindroom.matrix.journal_ingress import _event_class_for
from mindroom.matrix.thread_history_result import thread_history_result
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix.visible_body import visible_content_from_content
from mindroom.matrix_content_keys import (
    REASONING_CONTENT_KEY,
    ROUTE_EVENT_TYPE,
    ROUTE_REVISION_KEY,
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
from mindroom.turn_origin import SenderKind, TurnIntent, TurnOrigin, TurnTrust
from mindroom.turn_record import RevisionSnapshotChangedError, SourceDisposition, TurnRecord
from mindroom.turn_store import TurnStore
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
from tests.support.turn_inputs import drain_coalescing, make_ingress_facts, make_pending_event, message_origin
from tests.support.turn_mocks import install_model_providers, make_visible_message
from tests.test_conversation_hydration import FakeClient, raw
from tests.test_media_delivery import image_bytes
from tests.test_reply_endings_characterization import (
    _REQUESTER,
    _ROOM,
    _SOURCE,
    _blocks,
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
)
from tests.test_response_redaction_recovery import _redaction
from tests.turn_dispatch_helpers import dispatch_test_turn

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    from mindroom.coalescing.batch import CoalescingKey, PendingEvent, PreparedTurn
    from mindroom.coalescing.gate import _GateEntry
    from mindroom.event_journal.goals import Goal
    from mindroom.history.types import HistoryScope
    from mindroom.hooks.context import AfterResponseContext, MessageEnvelope
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelRequest
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.thread_history_result import ThreadHistoryResult
    from mindroom.message_target import MessageTarget
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.response_lifecycle import QueuedHumanNoticeReservation
    from mindroom.response_sources import SourceFate
    from mindroom.turn_store import SourcePreparation
    from mindroom.turns.facts import IngressFacts
    from tests.fakes.scripted_model import ScriptStep

pytestmark = pytest.mark.asyncio

_TOOL = "steer_flow_echo"
_AGENT_ID = "@mindroom_general:localhost"
_STEER = "$steer"
_STEER_TEXT = "Also print the date"
_BRIDGE_REQUESTER = "@bridge_123:localhost"
_RELAY_SENDER = "@mindroom_writer:localhost"
_RELAY_EVENT = "$relay"
_FIRST_BATCH = calls(tool_call("echo", "call-1", text="hi"), content="Looking. ")
_THINKING = "Checking the result."
# The judge's question is whether the reply should stop for the queue.
_WAIT = '{"decision": false}'
_CANNOT_WAIT = '{"decision": true}'
_APPROVAL_WAIT = "Waiting for approval: `echo`"
# What a resume that ends with no text of its own shows, so its approval finishes through its acknowledged FINAL.
_APPROVAL_FALLBACK = "Tool approval continuation completed"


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


async def _respond_person_approved(turn: _Turn, request: ResponseRequest) -> None:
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
    model.turns.extend([[*_FIRST_BATCH[:-1], Await(arrive), _FIRST_BATCH[-1]], answer("Finished."), answer("Next.")])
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
            model.turns.insert(0, [*_FIRST_BATCH[:-1], Await(while_first_replies), _FIRST_BATCH[-1]])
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

    async def arrive() -> None:
        content: dict[str, object] = {"msgtype": "m.text", "body": _STEER_TEXT}
        if case in {"edit", "self-mention"}:
            content["m.mentions"] = {"user_ids": [_AGENT_ID]}
        if case == "team-owned-by-other":
            content["m.mentions"] = {"user_ids": [_AGENT_ID, other]}
        if case == "image":
            await _dispatch_room_message(
                turn,
                "$image",
                2,
                {"msgtype": "m.image", "body": "photo.png", "url": "mxc://localhost/photo"},
                kind=EventKind.MEDIA,
            )
            # A caption to someone else may arrive while the upload is still waiting.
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
    model.turns.extend([[*_FIRST_BATCH[:-1], Await(arrive), _FIRST_BATCH[-1]], answer("Done."), answer("Next.")])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request())
        old_reply = await _reply(turn, _SOURCE)
        final = _last_edit(turn, old_reply.event_id)
        await drain_coalescing(turn.bot)

    assert _completed_run_metadata(final).get("ended_for") == ("steer" if steers else None)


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


def _withdraw_stopped_steer(
    helper: _Turn,
    monkeypatch: pytest.MonkeyPatch,
    thread: str,
    redact: Callable[[str], Awaitable[None]],
    *,
    case: str,
) -> tuple[Callable[[], Awaitable[None]], Callable[[], bool]]:
    withdrew = asyncio.Event()

    async def withdraw_edit() -> None:
        await redact("$queued-edit")
        withdrew.set()

    if not case.startswith("withdrawn-steer"):
        return withdraw_edit, withdrew.is_set
    server = FakeClient(events={_STEER: raw(_STEER, _STEER_TEXT, ts=5, sender=_REQUESTER, thread_id=thread)})
    monkeypatch.setattr(helper.bot.client, "room_get_event", server.room_get_event)
    monkeypatch.setattr(helper.bot.client, "room_get_event_relations", server.room_get_event_relations)
    gate_owner = helper.bot._coalescing_gate
    run_backlog = gate_owner._dispatch_active_follow_up_backlog
    admitted = False

    async def edit_stopped_queued_prompt(key: CoalescingKey, gate: _GateEntry) -> bool:
        nonlocal admitted
        queued = gate.queue[0].pending_event
        if queued.event.event_id == _STEER and not admitted:
            admitted = True
            assert queued.event.active_follow_up
            assert queued.notice is not None
            assert queued.notice.active
            assert queued.notice.stopped_reply
            replacement: dict[str, object] = {"msgtype": "m.text", "body": "Withdrawn steer text"}
            if case == "withdrawn-steer":
                replacement["m.mentions"] = {"user_ids": [_RELAY_SENDER]}
            relation = {"rel_type": "m.replace", "event_id": _STEER}
            await _dispatch_room_message(
                helper,
                "$queued-edit",
                6,
                replacement | {"m.new_content": replacement, "m.relates_to": relation},
            )
            assert queued.event.source["content"][ROUTE_REVISION_KEY] == [6, "$queued-edit"]
            if case == "withdrawn-steer":
                assert queued.event.for_another_participant is True
                assert queued.notice is not None
                assert not queued.notice.active
                assert queued.notice.stopped_reply
                await withdraw_edit()
        return await run_backlog(key, gate)

    monkeypatch.setattr(gate_owner, "_dispatch_active_follow_up_backlog", edit_stopped_queued_prompt)
    return withdraw_edit, withdrew.is_set


@pytest.mark.parametrize(
    "case",
    [
        "adaptive",
        "mentions",
        "withdrawn-steer",
        "withdrawn-steer-snapshot",
        "withdrawn-steer-claimed",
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
    redaction_race = case not in {"adaptive", "mentions"} and not case.startswith("withdrawn-steer")
    keeps_mention = case in {"edit-before-read", "edit-after-claim"}
    if case == "adaptive":
        helper.bot.config.agents["general"].participation = ParticipationConfig(debounce_seconds=1)
    if case == "mentions" or case.startswith("withdrawn-steer"):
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
        if (
            case == "withdrawn-steer-snapshot"
            and not withdrew()
            and any(message.latest_event_id == "$queued-edit" for message in messages)
        ):
            await withdraw_edit()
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
            if case == "edit-after-claim":
                assert (await _reply(helper, _STEER)).event_id is None
                await edit_follow_up(_AGENT_ID)
            elif (request.source_event_revisions or {}).get(_STEER) == (6, "$queued-edit"):
                await withdraw_edit()
        return claimed

    if case in {"edit-after-claim", "withdrawn-steer-claimed"}:
        monkeypatch.setattr(helper.runner, "_claim_reply_span", edit_after_claim)
    prepare = TurnStore.prepare_pending_response_source
    dispatch = helper.bot._journal_dispatcher
    room = helper.bot.client.rooms[_ROOM]

    async def redact(event_id: str) -> None:
        event = _redaction(event_id)
        event.event_id = event.source["event_id"] = f"$redaction-{event_id[1:]}"
        await admit_dispatch_event(dispatch, room, event, EventKind.REDACTION, EventClass.ACTIONABLE)

    withdraw_edit, withdrew = _withdraw_stopped_steer(helper, monkeypatch, thread, redact, case=case)

    async def admit_redaction_after_snapshot(
        store: TurnStore,
        *,
        target: MessageTarget,
        source_event_ids: tuple[str, ...],
        thread_history: Sequence[ResolvedVisibleMessage] = (),
        selected_revision_ids: tuple[str, ...] = (),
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
            return await prepare(
                store,
                target=target,
                source_event_ids=source_event_ids,
                thread_history=thread_history,
                selected_revision_ids=selected_revision_ids,
            )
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
    assert withdrew() == case.startswith("withdrawn-steer")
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


async def _elect_queued_command(turn: _Turn, *, started_elsewhere: bool) -> None:
    journal = turn.bot.orchestrator.event_journal_store()
    owner = _RELAY_SENDER if started_elsewhere else _AGENT_ID
    await journal.claim_room_event(_ROOM, _SOURCE, COMMAND_CLAIM_PURPOSE, owner)
    if started_elsewhere:
        rows = journal.turn_records("writer")
        pending = await rows.write(
            turn_rows.record_pending_turn,
            TurnRecord.create([_SOURCE], completed=False),
            room_id=_ROOM,
        )
        assert isinstance(pending, turn_rows.PendingTurn)
        assert pending.record.turn_key is not None
        await rows.write(turn_rows.record_command_started, turn_key=pending.record.turn_key)


def _record_queued_edit_hook_bodies(
    monkeypatch: pytest.MonkeyPatch,
    *,
    withdraw_at: str,
    edited_body: str,
    withdraw_edit: Callable[[], Awaitable[None]],
) -> list[str]:
    bodies: list[str] = []

    async def check_revision(_self: IngressHookRunner, *, envelope: MessageEnvelope, **_kwargs: object) -> bool:
        bodies.append(envelope.body)
        if withdraw_at == "during-suppression" and envelope.body == edited_body:
            await withdraw_edit()
            return True
        if withdraw_at == "claimed-suppressed":
            return envelope.body == "Original question"
        return withdraw_at == "snapshot" and envelope.body == edited_body

    if withdraw_at in {"snapshot", "during-suppression", "claimed-suppressed"} or withdraw_at.startswith(
        "command-started-elsewhere",
    ):
        monkeypatch.setattr(IngressHookRunner, "emit_message_received_hooks", check_revision)
    return bodies


@pytest.mark.parametrize(
    ("withdraw_at", "expected"),
    [
        ("never", "Latest question"),
        ("queued", "Original question"),
        ("queued-db-error", "Original question"),
        ("snapshot", "Original question"),
        ("during-suppression", "Original question"),
        ("command", "Original question"),
        ("command-started-elsewhere", None),
        ("command-started-elsewhere-then-text", None),
        ("mentions", "Original question"),
        ("sidecar", "Original question"),
        ("claimed", "Original question"),
        ("claimed-suppressed", None),
        ("earlier", "Earlier revision"),
        ("authored-wrapper", None),
        ("authored-nested", None),
        ("authored-both", None),
        ("deleted", None),
        ("M_NOT_FOUND", "Next question"),
        ("M_FORBIDDEN", "Next question"),
    ],
)
async def test_queued_edit_answers_only_the_surviving_revision(  # noqa: C901, PLR0912, PLR0915 - journal intake and locked admission
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    withdraw_at: str,
    expected: str | None,
) -> None:
    """Replay a withdrawn edit using the surviving source, never a second reply."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        scripts={"default": [answer("Done.")]},
        seed_source=False,
    )
    room = _room()
    client = turn.bot.client
    client.rooms[_ROOM] = room
    turn.bot.config.agents["general"].thread_mode = "thread"
    dispatch = turn.bot._journal_dispatcher
    root = None if withdraw_at == "queued" else "$thread"
    latest, earlier, next_source = "$latest", "$earlier", "$next"
    hidden = withdraw_at.startswith("M_")
    authored = withdraw_at.startswith("authored-")
    original = raw(_SOURCE, "Original question", ts=2, sender=_REQUESTER, thread_id=root)
    mentions = {"user_ids": [_AGENT_ID]}
    original["content"]["m.mentions"] = mentions
    started_elsewhere = withdraw_at.startswith("command-started-elsewhere")
    second_edit = withdraw_at == "command-started-elsewhere-then-text"
    has_previous = withdraw_at == "earlier" or authored or second_edit
    edited_body = "!help" if withdraw_at.startswith("command") and not second_edit else "Latest question"
    edit = raw(latest, edited_body, ts=4, sender=_REQUESTER, replaces=_SOURCE)
    if withdraw_at == "mentions":
        turn.bot.config.rooms[_ROOM] = RoomConfig(reply_mode="mentions")
    edit["content"]["m.new_content"]["m.mentions"] = {"user_ids": []} if withdraw_at == "mentions" else mentions
    previous = raw(earlier, "!help" if second_edit else "Earlier revision", ts=3, sender=_REQUESTER, replaces=_SOURCE)
    previous["content"]["m.new_content"]["m.mentions"] = mentions
    marker = {AGENT_AUTHORED_KEY: _AGENT_ID}
    previous["content"].update({"authored-wrapper": marker, "authored-both": marker}.get(withdraw_at, {}))
    previous["content"]["m.new_content"].update(
        {"authored-nested": marker, "authored-both": marker}.get(withdraw_at, {}),
    )
    # The server deliberately does not bundle m.replace in the original event.
    server = FakeClient(
        events={_SOURCE: original},
        relations={_SOURCE: [previous] if has_previous else []},
    )
    original_kind = EventKind.MESSAGE
    if withdraw_at == "sidecar":
        original_kind = EventKind.MEDIA
        mxc = "mxc://localhost/long-text"
        server.sidecars[mxc] = json.dumps(original["content"])
        original["content"].update(
            msgtype="m.file",
            body="Preview",
            url=mxc,
            info={"mimetype": "application/json"},
        )
        original["content"]["io.mindroom.long_text"] = {"version": 2, "encoding": "matrix_event_content_json"}
        monkeypatch.setattr(client, "send", server.send)
    monkeypatch.setattr(client, "room_get_event", server.room_get_event)
    monkeypatch.setattr(client, "room_get_event_relations", server.room_get_event_relations)
    monkeypatch.setattr(TurnIngress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))

    resolutions: list[bool | None] = []
    resolve = TurnIngress.refresh_queued_revision

    async def resolve_after_db_error(ingress: TurnIngress, pending_event: PendingEvent) -> bool | None:
        if not resolutions:
            resolutions.append(None)
            message = "Journal read failed"
            raise RuntimeError(message)
        resolutions.append(await resolve(ingress, pending_event))
        return resolutions[-1]

    if withdraw_at == "queued-db-error":
        monkeypatch.setattr("mindroom.coalescing.gate._REVISION_RETRY_SECONDS", 0.01)
        monkeypatch.setattr(TurnIngress, "refresh_queued_revision", resolve_after_db_error)

    async def withdraw(target: str) -> None:
        await admit_dispatch_event(dispatch, room, _redaction(target), EventKind.REDACTION, EventClass.ACTIONABLE)

    hook_bodies = _record_queued_edit_hook_bodies(
        monkeypatch,
        withdraw_at=withdraw_at,
        edited_body=edited_body,
        withdraw_edit=lambda: withdraw(latest),
    )
    prompt_summary = AsyncMock()
    if root is None:
        turn.bot.config.defaults.thread_summary_first_threshold = 1
        monkeypatch.setattr("mindroom.turns.dispatch.maybe_generate_prompt_summary", prompt_summary)

    selected_reads = 0

    async def read_projection(
        resolver: ConversationResolver,
        room_id: str,
        thread_id: str,
        **_kwargs: object,
    ) -> ThreadHistoryResult:
        nonlocal selected_reads
        reader = resolver.deps.conversation_reader
        page = await reader.store.read_conversation(room_id=room_id, thread_id=thread_id, limit=20)
        if page.refresh_pending:
            await reader.hydrator.resolve_refreshes(page.refresh_pending)
            page = await reader.store.read_conversation(room_id=room_id, thread_id=thread_id, limit=20)
        messages = projected_visible_messages(page)
        if any(msg.latest_event_id == latest for msg in messages):
            selected_reads += 1
            if (withdraw_at, selected_reads) in {
                ("snapshot", 1),
                ("command", 1),
                ("command-started-elsewhere", 1),
                ("command-started-elsewhere-then-text", 1),
                ("mentions", 1),
                ("claimed", 2),
                ("claimed-suppressed", 2),
                ("M_NOT_FOUND", 1),
                ("M_FORBIDDEN", 1),
            }:
                if withdraw_at.startswith("command"):
                    await _elect_queued_command(turn, started_elsewhere=started_elsewhere)
                await withdraw(latest)
        return thread_history_result(messages, is_full_history=True)

    monkeypatch.setattr(ConversationResolver, "_read_thread_messages", read_projection)
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        if root is not None:
            await _dispatch_room_message(
                turn,
                root,
                1,
                {"msgtype": "m.text", "body": "Context"},
                event_class=EventClass.CONTEXT_ONLY,
            )
        await _dispatch_room_message(turn, _SOURCE, 2, original["content"], kind=original_kind)
        assert turn.bot._coalescing_gate.has_pending_source_event(_SOURCE)
        if has_previous:
            marked = nio.Event.parse_event(previous)
            event_class = _event_class_for(
                nio.TimelineEventProvenance.LIVE,
                marked,
                EventKind.MESSAGE,
                sender_is_managed=lambda _: False,
            )
            assert event_class is (EventClass.CONTEXT_ONLY if authored else EventClass.ACTIONABLE)
            await admit_dispatch_event(dispatch, room, marked, EventKind.MESSAGE, event_class)
        await _dispatch_room_message(turn, latest, 4, edit["content"])
        if hidden:
            server.hidden_events[_SOURCE] = withdraw_at
        if authored or withdraw_at in {"queued", "queued-db-error", "earlier", "deleted", "sidecar"}:
            await withdraw(_SOURCE if withdraw_at == "deleted" else latest)
        await drain_coalescing(turn.bot)
        if hidden:
            # The denied original must not keep the room lane from admitting the next receipt.
            await _dispatch_room_message(turn, next_source, 5, {"msgtype": "m.text", "body": "Next question"})
        await dispatch.drain_once()
        if retry := dispatch._worker._room_retries.get(_ROOM):
            await retry.task
            await dispatch.drain_once()
        await drain_coalescing(turn.bot)

    assert hook_bodies == {
        "snapshot": ["Original question"],
        "during-suppression": [edited_body, "Original question"],
        "claimed-suppressed": [edited_body, "Original question"],
    }.get(withdraw_at, [])
    if withdraw_at == "queued-db-error":
        # The gate asked again itself, and the second answer replaced the withdrawn text; any later check found it current.
        assert resolutions[:2] == [None, True]
        assert True not in resolutions[2:]
    if hidden or expected is None:
        assert not await turn.bot.journal_principal().is_pending(_SOURCE)
        if withdraw_at == "claimed-suppressed":
            assert not turn.bot._turn_store.has_live_turn_claim(_SOURCE)
            reply = await _reply(turn, _SOURCE)
            assert reply.state is rl.ReplyState.GONE
            assert reply.current_span_id is None
        else:
            assert await turn.bot.journal_principal().replies.for_sources((_SOURCE,)) is None
    requests = turn.models["default"].requests
    assert len(requests) == (0 if expected is None else 1)
    if expected is None:
        return
    contents = "\n".join(_contents(requests[0]))
    bodies = ("Original question", "Earlier revision", edited_body, "Next question")
    assert {body for body in bodies if body in contents} == {expected}
    await _assert_settled(turn, next_source if hidden else _SOURCE)
    if root is None:
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
        assert [call.kwargs["prompt"] for call in prompt_summary.await_args_list] == [expected]


@pytest.mark.parametrize("withdraw_at", ["before-selection", "peer-command", "after-snapshot", "after-claim"])
async def test_withdrawn_edit_in_active_follow_up_batch(  # noqa: PLR0915 - controlled intake and snapshot timing
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    withdraw_at: str,
) -> None:
    """Live Queue keeps Alice ahead of Bob; late replay cannot run a batched edit as a command."""
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts={"default": []}, seed_source=False)
    late = withdraw_at.startswith("after-")
    bob, root = "@bob:localhost", "$thread"
    room = _room(bob)
    room.members_synced = True
    client = turn.bot.client
    client.rooms[_ROOM] = room
    turn.bot.config.agents["general"].thread_mode = "thread"
    dispatcher = turn.bot._journal_dispatcher
    selected, peer, bob_follow_up = "$alice", "$alice-peer", "$bob"
    withdrawn = "$withdrawn"
    edited, edited_body = (
        (peer, "/goal status") if withdraw_at == "peer-command" else (selected, "Withdrawn Alice text")
    )
    original = raw(selected, "Alice original", ts=3, sender=_REQUESTER, thread_id=root)
    original["content"][MID_TURN_MODE_KEY] = "queue"
    peer_original = raw(peer, "Alice peer", ts=4, sender=_REQUESTER, thread_id=root)
    server = FakeClient(events={selected: original, peer: peer_original})
    monkeypatch.setattr(client, "room_get_event", server.room_get_event)
    monkeypatch.setattr(client, "room_get_event_relations", server.room_get_event_relations)
    executor = type(turn.bot._command_turn_executor)
    command = AsyncMock(return_value=False)
    monkeypatch.setattr(executor, "execute_if_owned", command)
    withdrew = False
    selected_reads = 0
    withdraw_on_read = {"after-snapshot": 1, "after-claim": 2}.get(withdraw_at)

    async def withdraw() -> None:
        nonlocal withdrew
        await admit_dispatch_event(dispatcher, room, _redaction(withdrawn), EventKind.REDACTION, EventClass.ACTIONABLE)
        withdrew = True

    async def read_projection(
        resolver: ConversationResolver,
        room_id: str,
        thread_id: str,
        **_kwargs: object,
    ) -> ThreadHistoryResult:
        nonlocal selected_reads
        messages = await _projected_thread_messages(resolver, room_id, thread_id)
        selected_reads += any(message.latest_event_id == withdrawn for message in messages)
        if selected_reads == withdraw_on_read and not withdrew:
            await withdraw()
        return thread_history_result(messages, is_full_history=True)

    monkeypatch.setattr(ConversationResolver, "_read_thread_messages", read_projection)
    mentioned = {"m.mentions": {"user_ids": [_AGENT_ID]}}
    threaded: dict[str, object] = {
        "msgtype": "m.text",
        "m.relates_to": {"rel_type": "m.thread", "event_id": root},
        MID_TURN_MODE_KEY: "queue",
    }

    async def queue_follow_ups() -> None:
        await _dispatch_room_message(turn, selected, 3, original["content"])
        await _dispatch_room_message(turn, peer, 4, threaded | {"body": "Alice peer"})
        if late:
            command_edit = raw("$command-edit", "/model default", ts=5, sender=_REQUESTER, replaces=peer)
            await _dispatch_room_message(turn, "$command-edit", 5, command_edit["content"])
        edit = raw(withdrawn, edited_body, ts=6, sender=_REQUESTER, replaces=edited)
        await _dispatch_room_message(turn, withdrawn, 6, edit["content"])
        await _dispatch_room_message(
            turn,
            bob_follow_up,
            7,
            threaded | mentioned | {"body": "Bob follow-up"},
            sender=bob,
        )
        if not late:
            await withdraw()

    model = turn.models["default"]
    model.turns.extend([[Await(queue_follow_ups), *answer("First answer")], *[answer("Follow-up answer")] * 3])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await _dispatch_room_message(
            turn,
            root,
            1,
            {"msgtype": "m.text", "body": "Context from Bob"},
            sender=bob,
            event_class=EventClass.CONTEXT_ONLY,
        )
        await _dispatch_room_message(turn, _SOURCE, 2, threaded | mentioned | {"body": "First question"})
        await drain_coalescing(turn.bot)
        await dispatcher.drain_once()
        if retry := dispatcher._worker._room_retries.get(_ROOM):
            await retry.task
            await dispatcher.drain_once()
        await drain_coalescing(turn.bot)

    assert withdrew
    command.assert_not_awaited()
    first, alice, alice_peer, bob_reply = [
        await _reply(turn, source) for source in (_SOURCE, selected, peer, bob_follow_up)
    ]
    assert all(reply.state is rl.ReplyState.COMPLETED for reply in (first, alice, alice_peer, bob_reply))
    assert bob_reply.reply_id not in {alice.reply_id, alice_peer.reply_id}
    prompts = ["\n".join(_contents(request)) for request in model.requests]
    alice_peer_body = "/model default" if late else "Alice peer"
    assert all(
        any(body in prompt for prompt in prompts[1:]) for body in ("Alice original", alice_peer_body, "Bob follow-up")
    )
    assert not any(edited_body in prompt for prompt in prompts)
    if not late:
        assert alice.reply_id == alice_peer.reply_id
        assert first.created_at_ns < alice.created_at_ns < bob_reply.created_at_ns
        assert len(prompts) == 3
        assert "Alice original" in prompts[1]
        assert "Alice peer" in prompts[1]
        assert "Bob follow-up" in prompts[2]
    for source_id in (selected, peer, bob_follow_up):
        assert not await turn.bot.journal_principal().is_pending(source_id)


@pytest.mark.parametrize(
    ("first_for_another", "withdrawn_body", "shown_for_another", "original_for_another", "upload", "sender"),
    [
        pytest.param(None, "/goal status", None, None, False, _REQUESTER, id="command"),
        pytest.param(None, "Deleted", True, None, False, _REQUESTER, id="for-another"),
        pytest.param(None, "Deleted", True, None, True, _REQUESTER, id="for-another-after-upload"),
        pytest.param(True, "", None, True, False, _REQUESTER, id="blank-originally-for-another"),
        pytest.param(None, "Deleted", True, None, False, "@bob:localhost", id="other-sender"),
    ],
)
async def test_withdrawn_edit_ends_no_follow_up_batch(
    first_for_another: bool | None,
    withdrawn_body: str,
    shown_for_another: bool | None,
    original_for_another: bool | None,
    upload: bool,
    sender: str,
) -> None:
    """The edit that ended a batch is checked before the batch is claimed; another sender's is left for their own."""
    log: list[object] = []
    idle = asyncio.Event()

    async def wait_for_idle(_room_id: str, _thread_id: str | None) -> None:
        await idle.wait()

    async def refresh(view: PendingEvent) -> bool:
        log.append(f"refresh {view.event.event_id}")
        view.replace_queued_content(
            "Second",
            {"msgtype": "m.text", "body": "Second"},
            for_another_participant=original_for_another,
        )
        return True

    async def dispatch(turn: PreparedTurn) -> None:
        log.append(turn.handled_turn.source_event_ids)

    def text(event_id: str, body: str, sender: str, *, for_another: bool | None) -> PreparedIngress:
        source = raw(event_id, body, sender=sender)
        return PreparedIngress(sender, event_id, body, source, for_another_participant=for_another)

    second = text("$second", withdrawn_body, sender, for_another=shown_for_another)
    second.source["content"][ROUTE_REVISION_KEY] = [4, "$edit"]
    events = [text("$first", "First", _REQUESTER, for_another=first_for_another), second]
    if upload:
        photo = raw("$photo", "photo.png", sender=_REQUESTER)
        photo["content"] |= {"msgtype": "m.image", "filename": "photo.png", "url": "mxc://localhost/photo"}
        image = nio.Event.parse_event(photo)
        assert isinstance(image, nio.RoomMessageImage)
        events.insert(1, prepare_media_ingress(image))
    gate = CoalescingGate(
        dispatch_turn=dispatch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_for_idle,
        refresh_queued_revision=refresh,
    )
    key = active_follow_up_coalescing_key(_ROOM, "$thread")
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        for event in events:
            pending = make_pending_event(event, _room(), source_kind="message", active_follow_up=True)
            await gate.admit(
                key,
                source_event_id=event.event_id,
                ready_result=ReadyPendingEvent(pending_event=pending),
            )
        idle.set()
        await gate.drain_all()

    if sender == _REQUESTER:
        assert log == ["refresh $second", tuple(event.event_id for event in events)]
    else:
        assert log == [("$first",), "refresh $second", ("$second",)]


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize(
    "case",
    ["auto", "auto-before-publication", "auto-edited-again", "auto-stopped", "auto-stopped-before-callback", "steer"],
)
async def test_withdrawn_queued_edit_leaves_the_running_judge(  # noqa: C901, PLR0915 - one intake flow withdrawn at each point
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """A deleted edit is not judged, keeps a Stop it caused, and leaves its message to steer or be judged once edited."""
    stopped, edited_again = case.startswith("auto-stopped"), case == "auto-edited-again"
    verdicts = [answer(_CANNOT_WAIT)] if stopped or edited_again else []
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": [], "judge": verdicts}, judge=True)
    client, dispatcher, room = turn.bot.client, turn.bot._journal_dispatcher, _room()
    client.rooms[_ROOM] = room
    server = FakeClient(events={_STEER: raw(_STEER, _STEER_TEXT, ts=2, sender=_REQUESTER)})
    monkeypatch.setattr(client, "room_get_event", server.room_get_event)
    monkeypatch.setattr(client, "room_get_event_relations", server.room_get_event_relations)
    steers, deleted = case == "steer", "Deleted text"
    answered = "Fresh text" if edited_again else _STEER_TEXT

    def queued_notice() -> QueuedHumanNoticeReservation:
        queued = turn.bot._coalescing_gate.pending_text(_ROOM, _STEER, _REQUESTER)
        assert queued is not None
        assert queued[1].notice is not None
        return queued[1].notice

    async def withdraw() -> None:
        await admit_dispatch_event(dispatcher, room, _redaction("$edit"), EventKind.REDACTION, EventClass.ACTIONABLE)

    async def withdraw_while_reading(*args: Any, **kwargs: Any) -> tuple[str | None, dict[str, Any] | None]:  # noqa: ANN401
        await withdraw()
        return await extract_visible_edit_body(*args, **kwargs)

    if case == "auto-before-publication":
        monkeypatch.setattr("mindroom.turns.ingress.extract_visible_edit_body", withdraw_while_reading)

    async def arrive() -> None:
        content = {"msgtype": "m.text", "body": _STEER_TEXT, MID_TURN_MODE_KEY: "steer" if steers else "auto"}
        await _dispatch_room_message(turn, _STEER, 2, content)
        queue = turn.runner.lifecycle_coordinator._conversation_for(_target())
        assert [message.text for message in queue.pending_message_snapshot()] == [_STEER_TEXT]
        edit = raw("$edit", deleted, ts=3, sender=_REQUESTER, replaces=_STEER)
        await _dispatch_room_message(turn, "$edit", 3, edit["content"])
        if case != "auto-before-publication":
            assert [message.text for message in queue.pending_message_snapshot()] == [deleted]
            if stopped:
                return  # The judge reads this edit and stops the reply for it.
            await withdraw()
            await dispatcher.drain_once()
        assert [message.text for message in queue.interrupting_snapshot()] == ([""] if steers else [])
        assert queued_notice().stopped_reply is steers
        if edited_again:
            queue.add_waiting_human_message("$later", mode=MidTurnMode.QUEUE)
            again = raw("$edit-again", answered, ts=4, sender=_REQUESTER, replaces=_STEER)
            await _dispatch_room_message(turn, "$edit-again", 4, again["content"])
            assert [message.text for message in queue.interrupting_snapshot()] == [answered]
            assert [message.event_id for message in queue.pending_message_snapshot()] == [_STEER, "$later"]
            queue.consume_waiting_human_message("$later")

    gate_owner = turn.bot._coalescing_gate
    run_backlog = gate_owner._dispatch_active_follow_up_backlog

    async def withdraw_after_the_stop(key: CoalescingKey, gate: _GateEntry) -> bool:
        assert queued_notice().stopped_reply
        await withdraw()
        if case == "auto-stopped":
            await dispatcher.drain_once()
            assert queued_notice().stopped_reply
        monkeypatch.setattr(gate_owner, "_dispatch_active_follow_up_backlog", run_backlog)
        return await run_backlog(key, gate)

    if stopped:
        monkeypatch.setattr(gate_owner, "_dispatch_active_follow_up_backlog", withdraw_after_the_stop)

    model = turn.models["default"]
    model.turns.extend([[*_FIRST_BATCH[:-1], Await(arrive), _FIRST_BATCH[-1]], answer("Finished."), answer("Next.")])
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request())
        final = _last_edit(turn, (await _reply(turn, _SOURCE)).event_id)
        ended_early = steers or stopped or edited_again
        assert _completed_run_metadata(final).get("ended_for") == ("steer" if ended_early else None)
        await drain_coalescing(turn.bot)

    judged = [text for request in turn.models["judge"].requests for text in _contents(request)]
    assert len(turn.models["judge"].requests) == len(verdicts)
    assert any(deleted in text for text in judged) is stopped
    assert any(answered in text for text in judged) is edited_again
    assert _answered_sources(turn) == [_SOURCE, _STEER]
    contents = [text for request in model.requests for text in _contents(request)]
    assert not any(deleted in text for text in contents)
    follow_up = _contents(model.requests[-1])
    assert any(answered in text for text in follow_up)
    # The follow-up carries on the work its message stopped, even when the text that stopped it is gone.
    assert any(_STEER_CONTINUATION_LINE in text for text in follow_up) is ended_early


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(
    "case",
    [
        "before-start",
        "withdrawn-after-start",
        "uncertain",
        "earlier-command",
        "cold-singleton",
        "revoked-untargeted",
        "revoked-direct",
    ],
)
async def test_queued_command_recovers_checkpointed_result(  # noqa: C901, PLR0912, PLR0915 - interleaved command and retry
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """A singleton can start, then replay its checkpoint rather than answer or execute twice."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        scripts={"default": [answer("Wrong owner")]},
        seed_source=False,
    )
    room = _room()
    client = turn.bot.client
    client.rooms[_ROOM] = room
    dispatcher = turn.bot._journal_dispatcher
    turn.bot.config.agents["general"].access = ResponderAccessConfig(users=[_REQUESTER])
    latest = "$model-edit"
    original = raw(_SOURCE, "Original question", ts=1, sender=_REQUESTER)
    edit = raw(latest, "/model default", ts=2, sender=_REQUESTER, replaces=_SOURCE)
    revoke_routing = case.startswith("revoked-")
    if case == "revoked-direct":
        edit["content"]["m.new_content"]["m.mentions"] = {"user_ids": [_AGENT_ID]}
    server = FakeClient(events={_SOURCE: original}, relations={_SOURCE: [edit]} if case == "earlier-command" else {})
    monkeypatch.setattr(client, "room_get_event", server.room_get_event)
    monkeypatch.setattr(client, "room_get_event_relations", server.room_get_event_relations)
    monkeypatch.setattr(TurnIngress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))

    executor = unwrap_extracted_collaborator(turn.bot._command_turn_executor)
    visible = type(executor.deps.visible_responses)
    deliver = visible.deliver_recoverable_text
    checkpointed: list[str] = []
    journal = turn.bot.journal_principal()
    handle = AsyncMock(wraps=handle_command)
    monkeypatch.setattr(command_turn_executor, "handle_command", handle)

    if case in {"before-start", "uncertain"}:
        execute = executor.execute

        async def withdraw_before_start(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401
            monkeypatch.setattr(executor, "execute", execute)
            assert await executor.deps.turn_policy.has_command_claim(_ROOM, _SOURCE)
            assert await executor.deps.turn_policy.command_checkpoint_is_local(_ROOM, _SOURCE) is None
            await admit_dispatch_event(dispatcher, room, _redaction(latest), EventKind.REDACTION, EventClass.ACTIONABLE)
            await execute(*args, **kwargs)

        monkeypatch.setattr(executor, "execute", withdraw_before_start)

    async def lose_first_delivery(_self: object, command_turn: TurnRecord, **_kwargs: object) -> str:
        assert await executor.deps.turn_policy.has_command_claim(_ROOM, _SOURCE)
        persisted = await turn.bot._turn_store.get_turn_record(_SOURCE)
        assert persisted is not None
        assert persisted.command_execution_started
        assert persisted.command_result_text
        assert command_turn.command_result_text == persisted.command_result_text
        receipt = await journal.load_event(_SOURCE)
        assert receipt is not None
        content = receipt.source["content"]
        assert isinstance(content, dict)
        assert content[ROUTE_REVISION_KEY] == [2, latest]
        checkpointed.append(persisted.command_result_text)
        monkeypatch.setattr(visible, "deliver_recoverable_text", deliver)
        if case == "withdrawn-after-start" or revoke_routing:
            await admit_dispatch_event(dispatcher, room, _redaction(latest), EventKind.REDACTION, EventClass.ACTIONABLE)
        msg = "Simulated command result delivery failure"
        raise RuntimeError(msg)

    if case == "uncertain":
        handle.side_effect = RuntimeError("Interrupted after start, before recording a result")
    else:
        monkeypatch.setattr(visible, "deliver_recoverable_text", lose_first_delivery)
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        if case == "cold-singleton":
            # Restart has only the pending receipt, not the old gate or a command checkpoint.
            await admit_dispatch_event(
                dispatcher,
                room,
                nio.Event.parse_event(original),
                EventKind.MESSAGE,
                EventClass.ACTIONABLE,
            )
            await journal.revise_pending(
                _SOURCE,
                {**edit["content"]["m.new_content"], ROUTE_REVISION_KEY: [2, latest]},
            )
            # Without a checkpoint the replay queues the command; it starts, and loses its delivery, from the queue.
            await dispatcher.drain_once()
            assert turn.bot._coalescing_gate.has_pending_source_event(_SOURCE)
            assert not checkpointed
            await drain_coalescing(turn.bot)
            assert len(checkpointed) == 1
            assert await journal.is_pending(_SOURCE)
        else:
            await _dispatch_room_message(turn, _SOURCE, 1, original["content"])
            assert turn.bot._coalescing_gate.has_pending_source_event(_SOURCE)
            await _dispatch_room_message(turn, latest, 2, edit["content"])
            if case == "earlier-command":
                plain = raw("$plain", "Withdrawn question", ts=3, sender=_REQUESTER, replaces=_SOURCE)
                await _dispatch_room_message(turn, "$plain", 3, plain["content"])
                await admit_dispatch_event(
                    dispatcher,
                    room,
                    _redaction("$plain"),
                    EventKind.REDACTION,
                    EventClass.ACTIONABLE,
                )
            await drain_coalescing(turn.bot)
            if case != "earlier-command":
                receipt = await journal.load_event(_SOURCE)
                assert receipt is not None
                content = receipt.source["content"]
                assert isinstance(content, dict)
                assert content["body"] == ""
                assert await journal.is_pending(_SOURCE)
        if revoke_routing:
            # Only the saved claim distinguishes these two scrubbed receipts.
            store = turn.bot.orchestrator.event_journal_store()
            owner = await store.room_event_owner(_ROOM, _SOURCE, COMMAND_CLAIM_PURPOSE)
            assert owner == (_AGENT_ID if case == "revoked-direct" else f"{_AGENT_ID} untargeted")
            turn.bot.config.router.access = ResponderAccessConfig(
                users=["@owner:localhost"],
                current_room_members=False,
            )
            assert executor.deps.turn_policy.can_reply_to_sender_in_room(_REQUESTER, _ROOM)
        await dispatcher.drain_once()
        if retry := dispatcher._worker._room_retries.get(_ROOM):
            await retry.task
            await dispatcher.drain_once()
        await drain_coalescing(turn.bot)

    handle.assert_awaited_once()
    assert not turn.models["default"].requests
    if case == "revoked-untargeted":
        assert len(checkpointed) == 1
        assert not turn.homeserver.bodies
        assert not await journal.is_pending(_SOURCE)
        assert not turn.bot._turn_store.has_live_turn_claim(_SOURCE)
        return
    [result] = turn.homeserver.bodies
    if case == "uncertain":
        assert "outcome is uncertain" in result
    else:
        assert checkpointed == [result]
    await _assert_settled(turn, _SOURCE)


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize("withdraw_at", ["before-restart", "replay-queue"])
@pytest.mark.parametrize(
    ("restored", "first_text", "stage"),
    [
        pytest.param("/model default", False, "visible", id="visible-reply"),
        pytest.param("/model default", False, "visible-goal", id="visible-goal"),
        pytest.param("/model default", False, "claimed", id="claimed-but-unshown"),
        pytest.param("/model default", False, "tool", id="unshown-tool"),
        pytest.param("/goal write the report", False, "visible", id="goal-start"),
        pytest.param("/goal resume", False, "visible", id="goal-resume"),
        pytest.param("/goal write the report", True, "visible", id="goal-as-first-sent"),
    ],
)
async def test_restart_keeps_reply_ownership_when_a_withdrawn_edit_restores_a_command(  # noqa: C901, PLR0915 - one restart flow
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restored: str,
    first_text: bool,
    stage: str,
    withdraw_at: str,
) -> None:
    """A restored command or goal never takes over a reply that showed output or ran a tool."""
    shown = stage in {"visible", "visible-goal"}
    ran_tool = stage == "tool"
    running = asyncio.Event()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=not ran_tool,
        tools=[_TOOL] if ran_tool else [],
        scripts={"default": [[_blocks(running)]]},
        seed_source=False,
    )
    room = _room()
    turn.bot.client.rooms[_ROOM] = room
    turn.bot.config.agents["general"].thread_mode = "thread"
    dispatcher = turn.bot._journal_dispatcher
    latest = "$question-edit"
    original = raw(_SOURCE, restored if first_text else "Original question", ts=1, sender=_REQUESTER)
    command = raw("$command-edit", restored, ts=2, sender=_REQUESTER, replaces=_SOURCE)
    withdrawn = "/goal compare the forecasts" if stage == "visible-goal" else "Latest question"
    question = raw(latest, withdrawn, ts=3, sender=_REQUESTER, replaces=_SOURCE)
    server = FakeClient(events={_SOURCE: original}, relations={} if first_text else {_SOURCE: [command]})
    monkeypatch.setattr(turn.bot.client, "room_get_event", server.room_get_event)
    monkeypatch.setattr(turn.bot.client, "room_get_event_relations", server.room_get_event_relations)
    monkeypatch.setattr(TurnIngress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))

    async def stall_before_placeholder(*_args: object, **_kwargs: object) -> None:
        running.set()
        await asyncio.Event().wait()

    if ran_tool:
        turn.models["default"].turns.insert(0, _FIRST_BATCH)
        monkeypatch.setattr(turn.runner, "_send_placeholder", AsyncMock(return_value=None))
    elif not shown:
        monkeypatch.setattr(type(turn.runner), "_send_placeholder", stall_before_placeholder)

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        if first_text:
            # A goal waits for no debounce, so its edit is stored before the message is first read.
            event = nio.Event.parse_event(original)
            await admit_dispatch_event(dispatcher, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)
            content = {**question["content"]["m.new_content"], ROUTE_REVISION_KEY: [3, latest]}
            await turn.bot.journal_principal().revise_pending(_SOURCE, content)
            await dispatcher.drain_once()
        else:
            for event in (original, command, question):
                await _dispatch_room_message(turn, event["event_id"], event["origin_server_ts"], event["content"])
        assert turn.bot._coalescing_gate.has_pending_source_event(_SOURCE)
        draining = asyncio.create_task(turn.bot._coalescing_gate.drain_all())
        await running.wait()
        pending = await turn.bot._turn_store.get_turn_record(_SOURCE)
        assert pending is not None
        # A claimed reply and one that ran a tool can both have no Matrix writes.
        assert (pending.history_scope is not None, pending.response_event_id) == (True, None)
        interrupted = await _reply(turn, _SOURCE)
        assert (interrupted.event_id is not None, interrupted.reply_sequence) == (shown, int(shown))
        recorded = await turn.bot._reply_runtime.reply_tool_calls(interrupted.reply_id)
        if ran_tool:
            [call] = recorded
            assert (call.type, call.tool_name) == ("tool_call_completed", "echo")
            assert ("tool", "echoed hi") in [(m.role, m.content) for m in turn.models["default"].requests[1].messages]
        if withdraw_at == "before-restart":
            await admit_dispatch_event(dispatcher, room, _redaction(latest), EventKind.REDACTION, EventClass.ACTIONABLE)
        await turn.runner.inbox.finish_process_shutdown(timeout_seconds=4)
        await draining

        recovered = await _restart(turn, monkeypatch, tmp_path, answer("Recovered answer."))
        client = recovered.bot.client
        recovered.bot.config.agents["general"].thread_mode = "thread"
        client.rooms[_ROOM] = room
        monkeypatch.setattr(client, "room_get_event", server.room_get_event)
        monkeypatch.setattr(client, "room_get_event_relations", server.room_get_event_relations)
        if shown:
            # Command recovery looks for its answer in the room, which holds the model's placeholder.
            placeholder = {
                "type": "m.room.message",
                "event_id": interrupted.event_id,
                "sender": _AGENT_ID,
                "origin_server_ts": 4,
                "content": turn.homeserver.writes[0],
            }
            client.room_messages.return_value = nio.RoomMessagesResponse(
                room_id=_ROOM,
                chunk=[nio.Event.parse_event(placeholder)],
                start="",
                end=None,
            )
        await recovered.bot._take_over_replies()
        dispatcher = recovered.bot._journal_dispatcher
        await dispatcher.drain_once()
        if withdraw_at == "replay-queue":
            assert recovered.bot._coalescing_gate.has_pending_source_event(_SOURCE)
            await admit_dispatch_event(dispatcher, room, _redaction(latest), EventKind.REDACTION, EventClass.ACTIONABLE)
        await drain_coalescing(recovered.bot)

    assert await recovered.bot.journal_principal().goals.get(_ROOM, _SOURCE) is None
    requests = recovered.models["default"].requests
    resume = shown or ran_tool
    assert len(requests) == int(resume)
    record = await recovered.bot._turn_store.get_turn_record(_SOURCE)
    assert record is not None
    assert record.command_execution_started is not resume
    # One new event answers the source; every other write edits it.
    assert [t for c in turn.homeserver.writes if (t := reply_to_event_id_from_content(c))] == [_SOURCE]
    if resume:
        contents = "\n".join(_contents(requests[0]))
        assert restored in contents
        assert withdrawn not in contents
        completed = await _reply(recovered, _SOURCE)
        assert completed.reply_id == interrupted.reply_id
        assert await recovered.bot._reply_runtime.reply_tool_calls(completed.reply_id) == recorded
        assert completed.state is rl.ReplyState.COMPLETED
        assert completed.event_id is not None
        if shown:
            assert completed.event_id == interrupted.event_id
        final = _last_edit(turn, completed.event_id)
        assert final[STREAM_STATUS_KEY] == "completed"
        assert "Recovered answer." in turn.homeserver.bodies[-1]
    else:
        assert turn.homeserver.bodies == [record.command_result_text]
    await _assert_settled(recovered, _SOURCE)


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize("restored", ["/model default", "/goal write the report"], ids=["command", "goal"])
async def test_batched_message_stays_conversation_when_its_replay_returns_late(  # noqa: PLR0915 - one restart flow
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restored: str,
) -> None:
    """One failed read lets the rest of a shown batch replay first; the restored text still starts nothing."""
    root, first, second, latest = "$thread", "$first", "$second", "$latest-edit"
    running = asyncio.Event()
    scripts = {"default": [[_blocks(running)]]}
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts=scripts, seed_source=False)
    room = _room()
    context = raw(root, "Context", ts=1, sender=_REQUESTER)
    questions = [
        raw(first, "First question", ts=2, sender=_REQUESTER, thread_id=root),
        raw(second, "Second question", ts=3, sender=_REQUESTER, thread_id=root),
    ]
    edits = [
        raw("$command-edit", restored, ts=4, sender=_REQUESTER, replaces=second),
        raw(latest, "Withdrawn question", ts=5, sender=_REQUESTER, replaces=second),
    ]
    for content in [q["content"] for q in questions] + [e["content"]["m.new_content"] for e in edits]:
        content["m.mentions"] = {"user_ids": [_AGENT_ID]}
    # The homeserver after the withdrawal: only the earlier edit is left.
    events = {event["event_id"]: event for event in (context, *questions)}
    server = FakeClient(events=events, relations={second: edits[:1]})

    def connect(connected: _Turn) -> None:
        client = connected.bot.client
        client.rooms[_ROOM] = room
        connected.bot.config.agents["general"].thread_mode = "thread"
        monkeypatch.setattr(client, "room_get_event", server.room_get_event)
        monkeypatch.setattr(client, "room_get_event_relations", server.room_get_event_relations)

    async def read_projection(
        resolver: ConversationResolver,
        room_id: str,
        thread_id: str,
        **_kwargs: object,
    ) -> ThreadHistoryResult:
        reader = resolver.deps.conversation_reader
        page = await reader.store.read_conversation(room_id=room_id, thread_id=thread_id, limit=20)
        await reader.hydrator.resolve_refreshes(page.refresh_pending)
        messages = await _projected_thread_messages(resolver, room_id, thread_id)
        return thread_history_result(messages, is_full_history=True)

    monkeypatch.setattr(ConversationResolver, "_read_thread_messages", read_projection)
    monkeypatch.setattr(TurnIngress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    connect(turn)
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await _dispatch_room_message(turn, root, 1, context["content"], event_class=EventClass.CONTEXT_ONLY)
        for event in (*questions, *edits):
            await _dispatch_room_message(turn, event["event_id"], event["origin_server_ts"], event["content"])
        draining = asyncio.create_task(turn.bot._coalescing_gate.drain_all())
        await running.wait()
        batch = await turn.bot._turn_store.get_turn_record(second)
        assert batch is not None
        assert batch.source_event_ids == (first, second)
        interrupted = await _reply(turn, second)
        assert interrupted.event_id is not None
        dispatcher = turn.bot._journal_dispatcher
        await admit_dispatch_event(dispatcher, room, _redaction(latest), EventKind.REDACTION, EventClass.ACTIONABLE)
        await turn.runner.inbox.finish_process_shutdown(timeout_seconds=4)
        await draining

        recovered = await _restart(turn, monkeypatch, tmp_path, answer("Recovered answer."))
        recovered.models["default"].turns.extend([answer("Later answer.")] * 3)
        bot, journal = recovered.bot, recovered.bot.journal_principal()
        connect(recovered)
        await bot._take_over_replies()
        dispatcher = bot._journal_dispatcher
        dispatcher._worker.deferral_scan_seconds = 0.01
        server.hidden_events[second] = "M_UNKNOWN"
        await dispatcher.drain_once()
        server.hidden_events.clear()
        await drain_coalescing(bot)
        assert [await journal.is_pending(source) for source in (first, second)] == [False, True]
        dispatcher.start()
        try:
            while await journal.is_pending(second):
                await asyncio.sleep(0.01)
                await drain_coalescing(bot)
        finally:
            await dispatcher.stop()

    assert await journal.goals.get(_ROOM, root) is None
    for source in (first, second):
        record = await bot._turn_store.get_turn_record(source)
        assert record is not None
        assert record.completed
        assert not record.command_execution_started
        assert (await _reply(recovered, source)).state is rl.ReplyState.COMPLETED
        assert not bot._turn_store.has_live_turn_claim(source)
    assert (await _reply(recovered, first)).event_id == interrupted.event_id
    prompts = ["\n".join(_contents(request)) for request in recovered.models["default"].requests]
    assert any(restored in prompt for prompt in prompts)
    assert not any("Withdrawn question" in prompt for prompt in prompts)


@pytest.mark.parametrize("prolonged", [False, True])
async def test_transient_queued_edit_recovery_does_not_block_job_cancel(  # noqa: C901, PLR0915 - run two controls through one worker
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prolonged: bool,
) -> None:
    """An unreadable source keeps its slot briefly, then its receipt; its room's other work proceeds either way."""
    scripts = {"default": [answer("Done"), answer("Done")]}
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts=scripts, seed_source=False)
    bot = turn.bot
    room = _room()
    bot.client.rooms[_ROOM] = room
    dispatcher = bot._journal_dispatcher
    original = raw(_SOURCE, "Original question", ts=1, sender=_REQUESTER)
    edit = raw("$edit", "Withdrawn question", ts=2, sender=_REQUESTER, replaces=_SOURCE)
    server = FakeClient(events={_SOURCE: original}, hidden_events={_SOURCE: "M_UNKNOWN"})
    monkeypatch.setattr(bot.client, "room_get_event", server.room_get_event)
    monkeypatch.setattr(bot.client, "room_get_event_relations", server.room_get_event_relations)
    monkeypatch.setattr(TurnIngress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    monkeypatch.setattr("mindroom.coalescing.gate._REVISION_RETRY_SECONDS", 0.01)
    if prolonged:
        bot.config.agents["general"].thread_mode = "thread"
        monkeypatch.setattr("mindroom.coalescing.gate._LANE_WAIT_STALL_SECONDS", 0.05)
        dispatcher._worker.deferral_scan_seconds = 0.01
    read_revision = ConversationHydrator.read_queued_revision
    failures = 0
    retried_while_unhealthy = asyncio.Event()
    cancellations = {f"$cancel{number}": asyncio.Event() for number in (1, 2)}

    async def observe_read(hydrator: ConversationHydrator, *args: object, **kwargs: object) -> object:
        nonlocal failures
        try:
            return await read_revision(hydrator, *args, **kwargs)
        except ConversationReadError:
            failures += 1
            if failures >= 2:
                retried_while_unhealthy.set()
            raise

    monkeypatch.setattr(ConversationHydrator, "read_queued_revision", observe_read)

    async def cancel(_room: nio.MatrixRoom, event: nio.UnknownEvent) -> None:
        cancellations[event.event_id].set()

    dispatcher.callbacks = replace(dispatcher.callbacks, on_job_cancel=cancel)

    async def admit_cancel(number: int) -> None:
        event = nio.Event.parse_event(
            {
                "type": "io.mindroom.background_job_cancel",
                "event_id": f"$cancel{number}",
                "sender": _REQUESTER,
                "origin_server_ts": 3 + number,
                "content": {"all": True},
            },
        )
        await admit_dispatch_event(dispatcher, room, event, EventKind.JOB_CANCEL, EventClass.ACTIONABLE)
        await cancellations[event.event_id].wait()

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await _dispatch_room_message(turn, _SOURCE, 1, original["content"])
        await _dispatch_room_message(turn, "$edit", 2, edit["content"])
        await admit_dispatch_event(dispatcher, room, _redaction("$edit"), EventKind.REDACTION, EventClass.ACTIONABLE)
        waiting = bot._coalescing_gate.pending_text(_ROOM, _SOURCE, _REQUESTER)
        assert waiting is not None
        dispatcher.start()
        drain = asyncio.create_task(drain_coalescing(bot))
        try:
            await retried_while_unhealthy.wait()
            if prolonged:
                await drain
            for number in (1, 2):
                await admit_cancel(number)
                if prolonged:
                    # The stalled source left its queue but still owes its answer.
                    assert bot._coalescing_gate.pending_text(_ROOM, _SOURCE, _REQUESTER) is None
                    assert await bot.journal_principal().is_pending(_SOURCE)
                    continue
                # The same view waits in the same queue; its source never went back to the room's journal lane.
                still_waiting = bot._coalescing_gate.pending_text(_ROOM, _SOURCE, _REQUESTER)
                assert still_waiting is not None
                assert still_waiting[0] == waiting[0]
                assert still_waiting[1] is waiting[1]
                assert _ROOM not in dispatcher._worker._room_retries
                assert await bot.journal_principal().is_pending(_SOURCE)
                assert not drain.done()
                assert not turn.models["default"].requests

            if prolonged:
                await _dispatch_room_message(turn, "$next", 6, {"msgtype": "m.text", "body": "Next question"})
                await drain_coalescing(bot)
                [other] = turn.models["default"].requests
                assert "Next question" in "\n".join(_contents(other))
                assert await bot.journal_principal().is_pending(_SOURCE)
            server.hidden_events.clear()
            if prolonged:
                while bot._coalescing_gate.pending_text(_ROOM, _SOURCE, _REQUESTER) is None:  # noqa: ASYNC110
                    await asyncio.sleep(0.01)
                await drain_coalescing(bot)
            await drain
        finally:
            drain.cancel()
            await dispatcher.stop()

    requests = turn.models["default"].requests
    assert len(requests) == (2 if prolonged else 1)
    assert "Original question" in "\n".join(_contents(requests[-1]))
    assert not any("Withdrawn question" in "\n".join(_contents(request)) for request in requests)
    await _assert_settled(turn, _SOURCE)


@pytest.mark.usefixtures("tools")
async def test_untranscribed_audio_stays_auto_when_the_steward_relays_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A route's address to its chosen responder cannot turn unknown audio into direct Steer."""
    turn = await _flow(tmp_path, monkeypatch, scripts={"default": [], "judge": [answer(_WAIT)]}, judge=True)
    router, _writer = _thread_observers(turn)
    turn.bot.orchestrator.steward = ROUTER_AGENT_NAME
    for name in ("general", "writer"):
        turn.bot.config.agents[name].thread_mode = "room"
    room = _room(_RELAY_SENDER)
    room.add_member(router.bot.matrix_id.full_id, "Router", None)
    room.members_synced = True
    for observer in (turn, router):
        observer.bot.client.rooms[_ROOM] = room
    monkeypatch.setattr("mindroom.voice.handler._download_audio", AsyncMock(return_value=None))
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )
    sent_modes: list[object] = []

    async def arrive() -> None:
        audio = {"msgtype": "m.audio", "body": "note.ogg", "url": "mxc://localhost/audio", MID_TURN_MODE_KEY: "steer"}
        await _dispatch_room_message(turn, "$audio", 2, audio, kind=EventKind.MEDIA)
        queue = turn.runner.lifecycle_coordinator._conversation_for(_target())
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            while not queue.pending_message_snapshot():  # noqa: ASYNC110 - voice readiness has its own task
                await asyncio.sleep(0.001)
        [original] = queue.pending_message_snapshot()
        assert original.mode is MidTurnMode.AUTO
        await _dispatch_room_message(router, "$audio", 2, audio, kind=EventKind.MEDIA)
        await drain_coalescing(router.bot)
        [content] = [
            call.kwargs["content"]
            for call in router.bot.client.room_send.await_args_list
            if call.kwargs["message_type"] == ROUTE_EVENT_TYPE
        ]
        sent_modes.append(content[MID_TURN_MODE_KEY])
        dispatch = turn.bot._journal_dispatcher
        await admit_dispatch_event(
            dispatch,
            room,
            parsed_route(content, sender=router.bot.matrix_id.full_id, origin_server_ts=3),
            EventKind.ROUTE,
            EventClass.ACTIONABLE,
        )
        await dispatch.drain_once()

    model = turn.models["default"]
    model.turns.extend(
        [[*_FIRST_BATCH[:-1], Await(arrive), _FIRST_BATCH[-1]], answer("Finished."), answer("Audio follow-up.")],
    )
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await turn.runner.generate_response(_first_request())
        await drain_coalescing(turn.bot)
    final = _last_edit(turn, (await _reply(turn, _SOURCE)).event_id)
    assert (sent_modes, _completed_run_metadata(final).get("ended_for")) == (["auto"], None)


@pytest.mark.usefixtures("tools")
@pytest.mark.parametrize(
    "case",
    [
        "thread",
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
        "unreadable",
        "unjoined",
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
    seed = case != "probe"
    general = await _turn(tmp_path, monkeypatch, streaming=True, tools=[_TOOL], scripts=models, seed_source=seed)
    router, writer = _thread_observers(general)
    steward = {"self": general, "other-steward": writer}.get(case, router)
    general.bot.orchestrator.steward = steward.bot.agent_name
    writer_id = writer.bot.matrix_id.full_id
    writer.bot.config.agents["writer"].model = "writer-model"
    await writer.bot._reply_runtime.start()
    if case in {"mixed", "mixed-auto", "redacted"}:
        monkeypatch.setattr(TurnIngress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    thread = None if case == "mentions" else "$thread"
    if thread is None:
        for name in ("general", "writer"):
            general.bot.config.agents[name].thread_mode = "room"
        general.bot.config.rooms[_ROOM] = RoomConfig(reply_mode="mentions")
    text = {"msgtype": "m.text", "body": _STEER_TEXT, MID_TURN_MODE_KEY: "steer"}
    if thread is not None:
        text["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread}
    if case == "unjoined":
        general.bot.config.agents["research"] = AgentConfig(display_name="Research", rooms=[_ROOM])
        persist_entity_accounts(general.bot.config, general.bot.runtime_paths)
        text["m.mentions"] = {"user_ids": ["@mindroom_research:localhost"]}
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
            [Await(arrive_before_output), *_FIRST_BATCH]
            if case == "probe"
            else [*_FIRST_BATCH[:-1], Await(arrive), _FIRST_BATCH[-1]],
            _streams_then_blocks("Partial steer answer", running) if case == "restart" else answer("General answers."),
        ],
    )
    writer_model.turns.append(answer("Writer answers."))
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        if case == "probe":
            initial = text | {"body": "General, start.", "m.mentions": {"user_ids": [_AGENT_ID]}}
            await _dispatch_room_message(general, _SOURCE, 3, initial)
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
        general.bot.client.download = AsyncMock(
            return_value=nio.DownloadResponse(body=image_bytes(), content_type="image/png", filename="photo.png"),
        )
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
        [*_FIRST_BATCH[:-1], Await(deliver), _FIRST_BATCH[-1]] if after_output else [Await(arrive_before_output)],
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
    ("turn_kind", "steer_sender", "steers_directly"),
    [
        ("job_follow_up", _REQUESTER, True),
        ("job_follow_up", "@other:localhost", False),
        ("scheduled", _REQUESTER, False),
    ],
    ids=["job-follow-up-requester", "job-follow-up-other-user", "scheduled-fire"],
)
async def test_job_follow_up_turn_steers_for_its_requester_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: type[_Tools],
    turn_kind: str,
    steer_sender: str,
    *,
    steers_directly: bool,
) -> None:
    """A running JOB_FOLLOW_UP binds its human requester so their Steer stops cleanly, while other users and scheduled turns fall back to Auto."""
    turn = await _flow(
        tmp_path,
        monkeypatch,
        scripts={"default": [_FIRST_BATCH, answer("Paused for follow-up.")]},
    )
    base = _first_request()
    if turn_kind == "job_follow_up":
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
    else:
        envelope = replace(
            base.response_envelope,
            origin=TurnOrigin(
                transport_sender_id=_AGENT_ID,
                requester_id=_REQUESTER,
                sender_entity_name="general",
                requester_entity_name=None,
                sender_kind=SenderKind.MANAGED_ENTITY,
                requester_kind=SenderKind.USER,
                intent=TurnIntent.SCHEDULED_FIRE,
                source_kind=SCHEDULED_SOURCE_KIND,
                trust=TurnTrust.TRUSTED_INTERNAL,
            ),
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

    assert seen_active_requester == [_REQUESTER if turn_kind == "job_follow_up" else None]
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
