"""Trusted plugin answers claim the very same Matrix prompt as on-room replies."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock

import nio
import pytest

from mindroom import response_runner
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.bot_runtime_view import RunPhase
from mindroom.coalescing.batch import PendingEvent, requester_coalescing_key
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.load_attempt import ConfigLoad
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND
from mindroom.event_journal.matrix_delivery import MatrixDeliveryWorker
from mindroom.event_journal.models import DeliveryProjectionPendingError, EventClass, EventKind
from mindroom.event_journal.store import EventJournalStore
from mindroom.goal_admission import admit_goal
from mindroom.hooks.decorators import hook
from mindroom.interactive_models import INTERACTIVE_PROMPT_KEY, interactive_prompt_from_content
from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.matrix.guarded_rooms import send_refused
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.orchestration.plugin_actions import bind_plugin_runtime
from mindroom.plugin_api import InteractiveAnswerRefusedError, InteractiveAnswerResult, answer_interactive_question
from mindroom.reply_lifecycle import ReplyState, WriteStage
from mindroom.response_sources import ResponseSources, Unclaimed, UnclaimedReason
from mindroom.tool_system.context_scope import bind_current_tool_call
from mindroom.tool_system.invocation import ToolCall
from mindroom.turns.facts import IngressFacts
from tests.approval_continuation_helpers import approval_continuation
from tests.bot_helpers import unique_room_send_responses
from tests.contacts.test_admission import CAROL, CONTACT_ROOM, _contact, _setup
from tests.contacts.test_turns import _bot as _contact_bot
from tests.journal_membership_helpers import admit_room_membership
from tests.reply_span_helpers import pause_shown_reply, paused_for_approval
from tests.response_runner_helpers import _bot, streamed_answer
from tests.runtime_fixture_helpers import _make_room_get_event_response
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.test_event_journal_store import (
    admit,
    interactive_edit,
    interactive_prompt,
    projection,
    reaction_content,
    sidecar,
)
from tests.test_generated_agents import CO_OWNER, OWNER

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.coalescing.batch import PreparedTurn
    from mindroom.config.main import Config
    from mindroom.event_journal.models import MatrixDelivery
    from mindroom.event_journal.projection import ProjectedEvent
    from mindroom.event_journal.turn_rows import PendingTurn
    from mindroom.hooks.context import ConfigReloadedContext
    from mindroom.orchestration.config_updates import ConfigUpdatePlan
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.turn_record import TurnRecord
    from tests.runtime_fakes import ReadyRuntime

_ROOM = "!room:localhost"
_REQUESTER = "@user:localhost"
_BRIDGE = "@bridge:localhost"
_QUESTION = "$question"
_THREAD = "$root"


@pytest.fixture(autouse=True)
def _unbind_plugin_runtime() -> Iterator[None]:
    yield
    bind_plugin_runtime(None)


def _serve(bot: AgentBot, room_id: str, *joined: str) -> AsyncMock:
    bot.running = True
    bind_plugin_runtime(bot.orchestrator)
    client = cast("AsyncMock", bot.client)
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(user, None, None) for user in (bot.matrix_id.full_id, *joined)],
        room_id=room_id,
    )
    _set_power(client, room_id)
    unique_room_send_responses(client)
    return client


def _set_power(
    client: AsyncMock,
    room_id: str,
    *,
    levels: dict[str, object] | None = None,
    encrypted: bool = False,
) -> None:
    events = [
        {"type": "m.room.create", "state_key": "", "sender": "@creator:localhost", "content": {"room_version": "12"}},
        {"type": "m.room.power_levels", "state_key": "", "content": levels or {}},
    ]
    if encrypted:
        events.append({"type": "m.room.encryption", "state_key": "", "content": {}})
    client.room_get_state.return_value = nio.RoomGetStateResponse(events=events, room_id=room_id)


async def _prompt(bot: AgentBot, room_id: str = _ROOM) -> None:
    store = bot.journal_principal()
    await admit(store, "$turn", room_id=room_id, thread_id=_THREAD, sender=_REQUESTER)
    await admit(
        store,
        _QUESTION,
        room_id=room_id,
        thread_id=_THREAD,
        ts=2000,
        sender=bot.matrix_id.full_id,
        event_class=EventClass.CONTEXT_ONLY,
        content={
            "msgtype": "m.text",
            "body": "Choose a color",
            INTERACTIVE_PROMPT_KEY: {
                "creator_agent": bot.agent_name,
                "source_event_id": "$turn",
                "question_text": "Choose a color",
                "options": {"1": "blue", "2": "red", "🔵": "blue", "🔴": "red"},
                "option_labels": {"1": "Blue", "2": "Red", "🔵": "Blue", "🔴": "Red"},
            },
        },
    )
    await store.settle("$turn")


def _assert_receipt(client: AsyncMock, sender: str) -> None:
    client.room_send.assert_awaited_once()
    notice = client.room_send.call_args.kwargs["content"]
    assert notice["msgtype"] == "m.notice"
    assert notice["m.mentions"] == {}
    assert notice["m.relates_to"] == {
        "rel_type": "m.thread",
        "event_id": _THREAD,
        "is_falling_back": False,
        "m.in_reply_to": {"event_id": _QUESTION},
    }
    assert "com.mindroom.original_sender" not in notice
    assert "com.mindroom.source_kind" not in notice
    views = ingestion_timeline_views(
        room_id=_ROOM,
        source={
            "type": "m.room.message",
            "event_id": "$receipt",
            "sender": sender,
            "origin_server_ts": 3000,
            "content": notice,
        },
        self_sender=sender,
        provenance=nio.TimelineEventProvenance.LIVE,
    )
    assert views is not None
    assert views[0].event_class is EventClass.CONTEXT_ONLY


@pytest.mark.asyncio
async def test_single_agent_concurrent_answer_receipt_and_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One winner queues a restartable human turn, replies in-thread, and binds an existing goal."""
    path = tmp_path / "answers.sqlite3"
    store = EventJournalStore.open_sqlite(path)
    bot = _bot(tmp_path, journal_store=store)
    bot.config.agents[bot.agent_name].access = ResponderAccessConfig(users=[_REQUESTER])
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    with pytest.raises(ValueError, match="current interactive question"):
        await answer_interactive_question(_QUESTION, 3, acting_user_id=_REQUESTER)
    first, second = await asyncio.gather(
        *(answer_interactive_question(_QUESTION, " 🔴 ", acting_user_id=_REQUESTER) for _ in range(2)),
    )
    assert {first.status, second.status} == {"answered", "already_answered"}
    (winner,) = (result for result in (first, second) if result.status == "answered")
    assert (winner.selected_key, winner.selected_label, winner.selected_value) == ("🔴", "Red", "red")
    _assert_receipt(client, bot.matrix_id.full_id)
    await store.backend.close()

    restarted_store = EventJournalStore.open_sqlite(path)
    try:
        restarted = _bot(tmp_path, journal_store=restarted_store)
        restarted.config.agents[restarted.agent_name].access = ResponderAccessConfig(users=[_REQUESTER])
        recovered_client = _serve(restarted, _ROOM, _REQUESTER)
        principal = restarted.journal_principal()
        (source,) = await principal.pending()
        assert source.kind is EventKind.INTERACTIVE_ANSWER
        goal = await restarted_store.goals.start(
            _ROOM,
            _THREAD,
            owner_entity=restarted.agent_name,
            owner_entity_kind="agent",
            requester_id=_REQUESTER,
            objective="Choose a color",
            invocation="earlier",
            reply_id="start",
        )
        assert goal is not None
        assert await restarted_store.goals.change(goal, "wait", "pending")
        runner = unwrap_extracted_collaborator(restarted._response_runner)
        generated = AsyncMock(return_value=Unclaimed(UnclaimedReason.DECLINED))
        monkeypatch.setattr(runner, "generate_response", generated)
        await restarted._journal_dispatcher.drain_once()
        await restarted._journal_dispatcher.drain_once()
        await restarted._coalescing_gate.drain_all()
        await runner.inbox.wait_for_source_owned_inbox_responses()
        generated.assert_awaited_once()
        request: ResponseRequest = generated.await_args.args[0]
        assert request.response_envelope.origin.may_answer_interactive_prompt
        assert request.response_envelope.origin.transport_sender_id == _REQUESTER
        assert request.history_boundary_event_id == source.event_id
        assert request.visible_event_ids == ()
        assert request.interactive_prompt_source_event_id == "$turn"
        assert request.response_envelope.target.reply_to_event_id == _QUESTION
        assert "red" in request.prompt
        bound, refusal = await admit_goal(
            restarted_store.goals,
            request,
            entity=restarted.agent_name,
            kind="agent",
            reply_id="answer",
            max_wakes=0,
        )
        assert refusal is None
        assert bound.owner_run is not None
        assert not await principal.is_pending(source.event_id)
        recovered_client.room_send.assert_awaited()
    finally:
        await restarted_store.backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [False, True])
async def test_one_joined_alias_must_have_send_power_even_in_an_encrypted_room(tmp_path: Path, encrypted: bool) -> None:
    """An unjoined admin grants no power; the joined level-0 alias needs permission to send a cleartext reaction."""
    bot = _bot(tmp_path)
    bot.config.authorization.aliases = {_REQUESTER: [_BRIDGE]}
    bot.config.agents[bot.agent_name].access = ResponderAccessConfig(users=[_REQUESTER])
    client = _serve(bot, _ROOM, _BRIDGE)
    await _prompt(bot)
    users = {_REQUESTER: 100, _BRIDGE: 0}
    levels = {"users": users, "events_default": 50, "events": {"m.reaction": 50, "m.room.encrypted": 50}}
    _set_power(client, _ROOM, levels=levels, encrypted=encrypted)
    with pytest.raises(InteractiveAnswerRefusedError):
        await answer_interactive_question(_QUESTION, 12, acting_user_id=_REQUESTER)
    client.room_send.assert_not_awaited()
    levels["events"]["m.reaction"] = 0
    _set_power(client, _ROOM, levels=levels, encrypted=encrypted)
    answer = await answer_interactive_question(_QUESTION, "blue", acting_user_id=_REQUESTER)
    assert answer.status == "answered"
    assert answer.selected_value == "blue"
    if encrypted:
        client.room_send.assert_not_awaited()  # The cached room is still plaintext.
    else:
        _assert_receipt(client, bot.matrix_id.full_id)
    (pending,) = await bot.journal_principal().pending()
    assert pending.sender == _BRIDGE
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id="@outsider:localhost")).status == "not_found"
    assert (await answer_interactive_question(_QUESTION, "2", acting_user_id=_REQUESTER)).status == "already_answered"


@pytest.mark.asyncio
async def test_encrypted_answer_checks_message_and_wrapper_power(tmp_path: Path) -> None:
    """A user without reaction power also needs the encrypted wrapper to send a message."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    levels = {"events_default": 50, "events": {"m.room.message": 0, "m.room.encrypted": 50}}
    _set_power(client, _ROOM, levels=levels, encrypted=True)
    with pytest.raises(InteractiveAnswerRefusedError):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    levels["events"]["m.room.encrypted"] = 0
    _set_power(client, _ROOM, levels=levels, encrypted=True)
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "answered"


@pytest.mark.asyncio
async def test_pending_first_prompt_edit_is_hidden_from_nonmembers(tmp_path: Path) -> None:
    """The first prompt can be an unacknowledged edit, but only an authorized user sees that it is pending."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    principal = bot.journal_principal()
    await admit(principal, "$turn", room_id=_ROOM, thread_id=_THREAD, sender=_REQUESTER)
    await admit(
        principal,
        _QUESTION,
        room_id=_ROOM,
        thread_id=_THREAD,
        sender=bot.matrix_id.full_id,
        event_class=EventClass.CONTEXT_ONLY,
        content={"msgtype": "m.text", "body": "Thinking..."},
    )
    edited = interactive_edit(_QUESTION, "Choose a shape", "circle", source_event_id="$turn")
    cast("dict[str, object]", edited[INTERACTIVE_PROMPT_KEY])["creator_agent"] = bot.agent_name
    await principal.enqueue_matrix_delivery(
        delivery_id="$edit",
        stage=WriteStage.FINAL,
        room_id=_ROOM,
        thread_id=_THREAD,
        payload=edited,
        edits_event_id=_QUESTION,
    )
    assert await principal.claim_matrix_delivery(delivery_id="$edit", stage=WriteStage.FINAL) is not None
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id="@outsider:localhost")).status == "not_found"
    client.room_get_state.assert_not_awaited()
    with pytest.raises(DeliveryProjectionPendingError, match="delivery projection is pending"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_new_prompt_is_pending_after_matrix_allocates_its_event_id(tmp_path: Path) -> None:
    """A successful send's exact ID is discoverable while its event is still being observed for projection."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    principal = bot.journal_principal()
    await admit(principal, "$turn", room_id=_ROOM, thread_id=_THREAD, sender=_REQUESTER)
    prompt = interactive_prompt("Pick a shape", "circle", source_event_id="$turn")
    cast("dict[str, object]", prompt[INTERACTIVE_PROMPT_KEY])["creator_agent"] = bot.agent_name

    async def observe(_delivery: MatrixDelivery, event_id: str) -> tuple[ProjectedEvent, ...]:
        assert (
            await answer_interactive_question(event_id, 1, acting_user_id="@outsider:localhost")
        ).status == "not_found"
        assert (await answer_interactive_question("$unrelated", 1, acting_user_id=_REQUESTER)).status == "not_found"
        client.room_get_state.assert_not_awaited()
        with pytest.raises(DeliveryProjectionPendingError, match="delivery projection is pending"):
            await answer_interactive_question(event_id, 1, acting_user_id=_REQUESTER)
        client.room_send.assert_not_awaited()
        return (
            projection(
                event_id,
                room_id=_ROOM,
                thread_id=_THREAD,
                sender=bot.matrix_id.full_id,
                ts=3000,
                event_class=EventClass.CONTEXT_ONLY,
                content=prompt,
            ),
        )

    worker = MatrixDeliveryWorker(store=principal, send=AsyncMock(return_value=_QUESTION), observe_delivered=observe)
    assert (
        await worker.deliver(
            delivery_id="$turn",
            stage=WriteStage.FINAL,
            room_id=_ROOM,
            thread_id=_THREAD,
            payload=prompt,
        )
        == _QUESTION
    )
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).selected_value == "circle"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "membership",
    [
        nio.JoinedMembersResponse([nio.RoomMember(_REQUESTER, None, None)], _ROOM),
        nio.JoinedMembersError("Not in this room", "M_FORBIDDEN", room_id=_ROOM, http_status=403),
        nio.JoinedMembersError("Unknown room", "M_NOT_FOUND", room_id=_ROOM, http_status=404),
    ],
    ids=["roster-without-bot", "forbidden", "room-not-found"],
)
async def test_prompt_is_not_found_when_its_bot_has_left(
    tmp_path: Path,
    membership: nio.JoinedMembersResponse | nio.JoinedMembersError,
) -> None:
    """A stale cache must not expose a question from a room the answering bot has left."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    client.joined_members.return_value = membership
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "not_found"
    client.room_get_state.assert_not_awaited()
    assert not await bot.journal_principal().pending()


@pytest.mark.asyncio
async def test_uncached_room_is_not_found_for_a_running_bot(tmp_path: Path) -> None:
    """A running bot that no longer syncs the room must not disclose a prior prompt."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    client.rooms = {}
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "not_found"
    client.joined_members.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable", ["missing", "stopped", "draining", "no_client", "quiesced"])
async def test_unavailable_owner_does_not_disclose_private_prompts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unavailable: str,
) -> None:
    """Until membership is verified, owner availability must not distinguish real and missing question IDs."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    match unavailable:
        case "missing":
            monkeypatch.setattr(type(bot.orchestrator), "agent_bots", {})
        case "stopped":
            bot.running = False
        case "draining":
            bot._runtime_view.phase = RunPhase.DRAINING
        case "no_client":
            bot.client = None
        case "quiesced":
            bot._runtime_view.ingestion_quiesced = True

    for requester in (_REQUESTER, "@former_member:localhost"):
        missing = await answer_interactive_question("$missing", 1, acting_user_id=requester)
        assert missing == InteractiveAnswerResult("not_found")
        assert await answer_interactive_question(_QUESTION, 1, acting_user_id=requester) == missing
    client.joined_members.assert_not_awaited()
    assert not await bot.journal_principal().pending()


@pytest.mark.asyncio
@pytest.mark.parametrize("question_id", [_QUESTION, "$missing"])
async def test_runtime_stop_during_lookup_is_reported_regardless_of_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    question_id: str,
) -> None:
    """A primary runtime change is a retryable failure for both real and unknown prompts."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    lookup = EventJournalStore.interactive_question_owner

    async def stop_after_lookup(store: EventJournalStore, question_event_id: str) -> tuple[str, str] | None:
        owner = await lookup(store, question_event_id)
        bind_plugin_runtime(None)
        return owner

    monkeypatch.setattr(EventJournalStore, "interactive_question_owner", stop_after_lookup)
    with pytest.raises(RuntimeError, match="Primary runtime stopped"):
        await answer_interactive_question(question_id, 1, acting_user_id=_REQUESTER)
    client.joined_members.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("joined", [False, True])
async def test_session_change_is_only_disclosed_to_a_joined_requester(tmp_path: Path, joined: bool) -> None:
    """A session move during the room check is retryable only after the caller's membership was verified."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, *([_REQUESTER] if joined else []))
    await _prompt(bot)
    previous_roster = client.joined_members.return_value

    async def read_members(_room_id: str) -> nio.JoinedMembersResponse:
        bot.client = None
        return previous_roster

    client.joined_members.side_effect = read_members
    if joined:
        with pytest.raises(RuntimeError, match="changed sessions"):
            await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    else:
        assert await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER) == InteractiveAnswerResult(
            "not_found",
        )
    assert not await bot.journal_principal().pending()


@pytest.mark.asyncio
async def test_membership_transport_failure_is_not_reported_as_not_found(tmp_path: Path) -> None:
    """A failed membership read cannot prove that either party has left."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    client.joined_members.return_value = nio.JoinedMembersError("Offline", "M_UNKNOWN", room_id=_ROOM, http_status=503)
    with pytest.raises(RuntimeError, match="room membership"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    client.joined_members.side_effect = OSError("Matrix unavailable")
    with pytest.raises(RuntimeError, match="room membership"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    assert not await bot.journal_principal().pending()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_contact_room_admits_parties_and_preserves_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a contact party can pick for the owner; replay reaches the runner under the contact send guard."""
    config, paths = _setup(tmp_path)
    _contact(paths)
    bot = _contact_bot(config, paths)
    config.agents[bot.agent_name].access = ResponderAccessConfig(users=[CO_OWNER])
    client = _serve(bot, CONTACT_ROOM, OWNER, CO_OWNER, CAROL)
    await _prompt(bot, CONTACT_ROOM)
    with pytest.raises(InteractiveAnswerRefusedError, match="contact room"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=CAROL)
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=OWNER)).status == "answered"
    client.room_send.assert_not_awaited()
    principal = bot.journal_principal()
    (source,) = await principal.pending()
    assert source.sender == OWNER
    assert source.source["contact_owner_id"] == source.source["run_requester_id"] == CO_OWNER

    guarded: list[bool] = []

    async def model(*_args: object, **_kwargs: object) -> str:
        guarded.append(send_refused(CONTACT_ROOM))
        return "The requester chose blue."

    runner = unwrap_extracted_collaborator(bot._response_runner)
    generated = AsyncMock(side_effect=model)
    monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(generated))
    await runner.handoff_runtime_source(source)
    await bot._coalescing_gate.drain_all()
    await runner.inbox.wait_for_source_owned_inbox_responses()
    generated.assert_awaited_once()
    context: ResponseTurnContext = generated.await_args.args[0]
    assert guarded == [True]
    assert context.requester_id == CO_OWNER
    assert context.current_sender_id == OWNER
    assert context.reply_to_event_id == _QUESTION
    assert "blue" in context.prompt
    assert not await principal.is_pending(source.event_id)
    # The collected contact answer runs normally but has no real source event to receive an 👀.
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_unresolved_grant_and_departure_never_claim_a_prompt(tmp_path: Path) -> None:
    """Reply membership remains an independent check; a leave during authorization takes the durable fence."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    bot.config.agents[bot.agent_name].access = ResponderAccessConfig(current_room_members=True)
    with pytest.raises(ReplyMembershipPendingError):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    bot.config.agents[bot.agent_name].access = ResponderAccessConfig(users=[_REQUESTER])
    principal = bot.journal_principal()
    successful_state = client.room_get_state.return_value

    async def depart(room_id: str) -> nio.RoomGetStateResponse:
        await admit_room_membership(principal, room_id, "leave")
        return successful_state

    client.room_get_state.side_effect = depart
    with pytest.raises(RuntimeError, match="membership has ended"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    assert not any(event.kind is EventKind.INTERACTIVE_ANSWER for event in await principal.pending())
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_plugin_answer_validates_before_lookup(tmp_path: Path) -> None:
    """Reject tool calls, malformed values, and non-human identities even for an unknown question."""
    bot = _bot(tmp_path)
    _serve(bot, _ROOM, _REQUESTER)
    with bind_current_tool_call(Mock(spec=ToolCall)), pytest.raises(RuntimeError, match="tool call"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    with pytest.raises(TypeError, match="option"):
        await answer_interactive_question(_QUESTION, True, acting_user_id=_REQUESTER)
    with pytest.raises(ValueError, match="question_event_id"):
        await answer_interactive_question("\0", 1, acting_user_id=_REQUESTER)
    with pytest.raises(InteractiveAnswerRefusedError, match="human"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=bot.matrix_id.full_id)
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "not_found"


@pytest.mark.asyncio
async def test_answer_waits_for_prompt_edit_and_contends_with_native_reaction(tmp_path: Path) -> None:
    """Only the installed revision can be answered, and both entry points consume it once."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    principal = bot.journal_principal()
    edited = interactive_edit(_QUESTION, "Choose a shape", "circle", source_event_id="$turn")
    cast("dict[str, object]", edited[INTERACTIVE_PROMPT_KEY])["creator_agent"] = bot.agent_name
    await principal.enqueue_matrix_delivery(
        delivery_id="$edit",
        stage=WriteStage.FINAL,
        room_id=_ROOM,
        thread_id=_THREAD,
        payload=edited,
        edits_event_id=_QUESTION,
    )
    assert await principal.claim_matrix_delivery(delivery_id="$edit", stage=WriteStage.FINAL) is not None
    with pytest.raises(DeliveryProjectionPendingError, match="delivery projection is pending"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    client.room_send.assert_not_awaited()
    await principal.acknowledge_matrix_delivery(
        delivery_id="$edit",
        stage=WriteStage.FINAL,
        event_id="$revision",
        delivered_projections=(
            projection(
                "$revision",
                room_id=_ROOM,
                thread_id=_THREAD,
                sender=bot.matrix_id.full_id,
                ts=3000,
                event_class=EventClass.CONTEXT_ONLY,
                content=edited,
            ),
        ),
    )
    with pytest.raises(ValueError, match="current interactive question"):
        await answer_interactive_question(_QUESTION, "blue", acting_user_id=_REQUESTER)
    await admit(
        principal,
        "$reaction",
        room_id=_ROOM,
        thread_id=_THREAD,
        sender=_REQUESTER,
        kind=EventKind.REACTION,
        ts=4000,
        content=reaction_content(_QUESTION, "1"),
    )
    native, plugin = await asyncio.gather(
        principal.claim_interactive_reaction(source_event_id="$reaction"),
        answer_interactive_question(_QUESTION, "1", acting_user_id=_REQUESTER),
    )
    if native is not None:
        assert native.selected_value == "circle"
        assert plugin.status == "already_answered"
        client.room_send.assert_not_awaited()
    else:
        assert plugin.status == "answered"
        assert plugin.selected_value == "circle"
        client.room_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_departure_settles_an_answer_committed_before_dispatch(tmp_path: Path) -> None:
    """A synthetic answer cannot resume under a later room membership."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    principal = bot.journal_principal()
    await admit_room_membership(principal, _ROOM, "join")
    await _prompt(bot)
    client.room_send.side_effect = OSError("Matrix unavailable")
    assert (await answer_interactive_question(_QUESTION, 2, acting_user_id=_REQUESTER)).status == "answered"
    client.room_send.assert_awaited_once()
    (source,) = await principal.pending()
    await admit_room_membership(principal, _ROOM, "leave")
    await admit_room_membership(principal, _ROOM, "join")
    assert not await principal.is_pending(source.event_id)


@pytest.mark.asyncio
async def test_plugin_answer_flushes_earlier_debounced_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The SDK answer uses the same requester barrier as a native selection."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    room = client.rooms[_ROOM]
    runner = unwrap_extracted_collaborator(bot._response_runner)
    gate = bot._coalescing_gate
    dispatched: list[str] = []
    earlier_dispatched = asyncio.Event()

    async def dispatch(turn: PreparedTurn) -> None:
        if turn.selection is None:
            dispatched.append("earlier")
            earlier_dispatched.set()
        else:
            assert await bot._interactive_selections.dispatch_selection_turn(turn)

    async def answer(_request: ResponseRequest) -> Unclaimed:
        dispatched.append("answer")
        return Unclaimed(UnclaimedReason.DECLINED)

    monkeypatch.setattr(gate, "_dispatch_turn", dispatch)
    monkeypatch.setattr(runner, "generate_response", answer)
    ticket = bot._turn_ingress.reserve_prompt_ingress_order(room, _REQUESTER)
    target = bot._conversation_resolver.build_message_target(
        room_id=_ROOM,
        thread_id=_THREAD,
        reply_to_event_id="$earlier",
    )
    ticket.admit(
        requester_coalescing_key(_ROOM, target.lifecycle_key.thread_id, _REQUESTER),
        PendingEvent(
            room=room,
            event=PreparedIngress(sender=_REQUESTER, event_id="$earlier", body="Earlier", source={}),
            facts=IngressFacts(
                physical_sender=_REQUESTER,
                physical_sender_is_human=True,
                source_kind=MESSAGE_SOURCE_KIND,
                lane_requester_id=_REQUESTER,
            ),
            text_debounce_seconds=20.0,
        ),
    )
    await asyncio.sleep(0)
    assert not earlier_dispatched.is_set()
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "answered"
    await bot._journal_dispatcher.drain_once()
    # Do not force-drain the gate: the new barrier itself must release the debounce.
    async with asyncio.timeout(3):
        await earlier_dispatched.wait()
        await gate.drain_all()
        await runner.inbox.wait_for_source_owned_inbox_responses()
    assert dispatched == ["earlier", "answer"]


@pytest.mark.asyncio
async def test_question_in_plugin_answer_reply_uses_real_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The follow-up's delivered content projects another answerable prompt on the original Matrix anchor."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    sent: dict[str, dict[str, object]] = {}

    def send(*, room_id: str, content: dict[str, object], **_kwargs: object) -> nio.RoomSendResponse:
        event_id = f"$out-{len(sent)}"
        sent[event_id] = content
        return nio.RoomSendResponse(event_id=event_id, room_id=room_id)

    def observe(_room_id: str, event_id: str) -> nio.RoomGetEventResponse:
        result = _make_room_get_event_response(event_id, sender=bot.matrix_id.full_id)
        if event_id in sent:
            result.event.source["content"] = sent[event_id]
            result.event.server_timestamp = 3000 + int(event_id.removeprefix("$out-"))
        return result

    client.room_send.side_effect = send
    client.room_get_event.side_effect = observe
    model = AsyncMock(
        return_value="Choose a shape.\n\n```interactive\n"
        '{"question":"Pick a shape", "options":[{"label":"Circle","value":"circle"}]}\n```',
    )
    monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(model))
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "answered"
    await bot._journal_dispatcher.drain_once()
    await bot._coalescing_gate.drain_all()
    runner = unwrap_extracted_collaborator(bot._response_runner)
    await runner.inbox.wait_for_source_owned_inbox_responses()
    model.assert_awaited_once()
    delivered = [call.kwargs["content"] for call in client.room_send.await_args_list]
    (prompt,) = (content for content in delivered if INTERACTIVE_PROMPT_KEY in content)
    assert prompt[INTERACTIVE_PROMPT_KEY]["source_event_id"] == "$turn"
    question = prompt["m.relates_to"]["event_id"]
    assert await bot.orchestrator.event_journal_store().interactive_question_owner(question) == (
        bot.journal_principal().principal_id,
        _ROOM,
    )
    assert (await answer_interactive_question(question, 1, acting_user_id=_REQUESTER)).selected_value == "circle"


async def _project_sdk_prompt(
    bot: AgentBot,
    *,
    edited: bool = False,
    unresolved: bool = False,
    options: dict[str, str] | None = None,
) -> dict[str, object]:
    principal = bot.journal_principal()
    if edited:
        await _prompt(bot)
        content = interactive_edit(_QUESTION, "Pick a shape", "circle", source_event_id="$turn")
        if unresolved:
            content = sidecar(content)
    else:
        await admit(principal, "$turn", room_id=_ROOM, thread_id=_THREAD, sender=_REQUESTER)
        await principal.settle("$turn")
        content = interactive_prompt("Pick a shape", "circle", source_event_id="$turn")
        if unresolved:
            content["io.mindroom.long_text"] = {"version": 2, "encoding": "matrix_event_content_json"}
            content["url"] = "mxc://example.org/body"
    metadata = cast("dict[str, object]", content[INTERACTIVE_PROMPT_KEY])
    metadata["creator_agent"] = bot.agent_name
    if options is not None:
        metadata["options"] = options
        metadata["option_labels"] = options
    await admit(
        principal,
        "$revision" if edited else _QUESTION,
        room_id=_ROOM,
        thread_id=_THREAD,
        sender=bot.matrix_id.full_id,
        ts=3000,
        event_class=EventClass.CONTEXT_ONLY,
        content=content,
    )
    return content


@pytest.mark.asyncio
@pytest.mark.parametrize("edited", [False, True], ids=["original", "edit"])
async def test_unresolved_sidecar_prompt_can_be_answered(tmp_path: Path, edited: bool) -> None:
    """Sidecar hydration is not a prerequisite for replaying the prompt with its original Matrix anchor."""
    bot = _bot(tmp_path)
    _serve(bot, _ROOM, _REQUESTER)
    await _project_sdk_prompt(bot, edited=edited, unresolved=True)
    store = bot.orchestrator.event_journal_store()
    visible = await store.backend.read(
        lambda tx: tx.fetchone("SELECT content_json FROM visible_messages WHERE logical_event_id = ?", (_QUESTION,)),
    )
    assert visible is not None
    assert visible["content_json"] is None
    result = await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    assert result.status == "answered"
    assert result.selected_value == "circle"
    principal = bot.journal_principal()
    (source,) = await principal.pending()
    assert source.source["prompt_source_event_id"] == "$turn"
    selection = await principal.stored_selection(source.event_id)
    assert selection is not None
    assert (selection.question_event_id, selection.question_text, selection.selected_value) == (
        _QUESTION,
        "Pick a shape",
        "circle",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("unresolved", [False, True], ids=["inline", "sidecar"])
async def test_answer_of_legacy_projected_prompt(tmp_path: Path, unresolved: bool) -> None:
    """Old projections still register, and anchor to the logical question if the old body is unresolved."""
    bot = _bot(tmp_path)
    _serve(bot, _ROOM, _REQUESTER)
    content = await _project_sdk_prompt(bot, unresolved=unresolved)
    store = bot.orchestrator.event_journal_store()
    await store.backend.write(
        lambda tx: tx.execute(
            "UPDATE interactive_questions SET question_json = json_remove(question_json, '$.source_event_id')",
        ),
    )
    principal = bot.journal_principal()
    prompt = interactive_prompt_from_content(content)
    assert prompt is not None
    assert await principal.interactive_prompt_is_current(room_id=_ROOM, question_event_id=_QUESTION, expected=prompt)
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "answered"
    (source,) = await principal.pending()
    assert source.source["prompt_source_event_id"] == (_QUESTION if unresolved else "$turn")


@pytest.mark.asyncio
@pytest.mark.parametrize("old", ["question", "anchor"])
async def test_old_epoch_prompt_is_not_found(tmp_path: Path, old: str) -> None:
    """Old projected history is not retryable, whether the stale epoch belongs to the prompt or its source."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _project_sdk_prompt(bot, unresolved=True)
    store = bot.orchestrator.event_journal_store()
    # Keep the projection as stale history while simulating a membership epoch advance.
    await store.backend.write(lambda tx: tx.execute("UPDATE room_membership SET membership_epoch = 1"))
    if old == "anchor":
        await store.backend.write(lambda tx: tx.execute("UPDATE visible_messages SET membership_epoch = 1"))
    assert await store.interactive_question_owner(_QUESTION) is not None
    assert await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER) == InteractiveAnswerResult(
        "not_found",
    )
    client.room_send.assert_not_awaited()
    assert not await bot.journal_principal().pending()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("option", "key", "value"),
    [("1", "1", "blue"), (" 1 ", "2", " 1 "), ("  1  ", "1", "blue"), ("  teal  ", "4", "teal")],
)
async def test_option_matching_keeps_exact_values_before_trimming(
    tmp_path: Path,
    option: str,
    key: str,
    value: str,
) -> None:
    """A string tries key then value before falling back to its trimmed form."""
    bot = _bot(tmp_path)
    _serve(bot, _ROOM, _REQUESTER)
    await _project_sdk_prompt(bot, options={"1": "blue", "2": " 1 ", "3": "1", "4": "teal"})
    answer = await answer_interactive_question(_QUESTION, option, acting_user_id=_REQUESTER)
    assert (answer.status, answer.selected_key, answer.selected_value) == ("answered", key, value)


async def _redact_sdk_prompt(bot: AgentBot, target: str) -> None:
    await admit(
        bot.journal_principal(),
        "$redaction",
        room_id=_ROOM,
        sender=_REQUESTER,
        ts=4000,
        kind=EventKind.REDACTION,
        redacts=target,
    )


async def _assert_scrubbed_answer(bot: AgentBot, event_id: str) -> None:
    principal = bot.journal_principal()
    assert not await principal.is_pending(event_id)
    assert await principal.stored_selection(event_id) is None
    store = bot.orchestrator.event_journal_store()
    row = await store.backend.read(
        lambda tx: tx.fetchone("SELECT state, source_json FROM journal_events WHERE event_id = ?", (event_id,)),
    )
    assert row is not None
    assert (row["state"], row["source_json"]) == ("settled", "")


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["$revision", _QUESTION], ids=["edit", "logical-question"])
async def test_redacted_prompt_cannot_replay_after_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    """Redaction discards the selected revision, and replay settles the pending answer without it."""
    path = tmp_path / "answers.sqlite3"
    store = EventJournalStore.open_sqlite(path)
    bot = _bot(tmp_path, journal_store=store)
    _serve(bot, _ROOM, _REQUESTER)
    await _project_sdk_prompt(bot, edited=True)
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "answered"
    (source,) = await bot.journal_principal().pending()
    await _redact_sdk_prompt(bot, target)
    try:
        principal = bot.journal_principal()
        assert await principal.stored_selection(source.event_id) is None
        assert await principal.is_pending(source.event_id)
    finally:
        await store.close()

    reopened = EventJournalStore.open_sqlite(path)
    try:
        restarted = _bot(tmp_path, journal_store=reopened)
        client = _serve(restarted, _ROOM, _REQUESTER)
        model = AsyncMock(return_value="should not run")
        monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(model))
        runner = unwrap_extracted_collaborator(restarted._response_runner)
        await restarted._journal_dispatcher.drain_once()
        await _assert_scrubbed_answer(restarted, source.event_id)
        # A replay that read the source just before redaction must be harmless too.
        await runner.handoff_runtime_source(source)
        await restarted._coalescing_gate.drain_all()
        await runner.inbox.wait_for_source_owned_inbox_responses()
        await _assert_scrubbed_answer(restarted, source.event_id)
        model.assert_not_awaited()
        client.room_send.assert_not_awaited()
    finally:
        await reopened.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["$revision", _QUESTION], ids=["edit", "logical-question"])
async def test_redaction_racing_turn_record_ends_plugin_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    """Even an in-flight selection stops without retry when the revision or logical question is redacted."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _project_sdk_prompt(bot, edited=True)
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "answered"
    principal = bot.journal_principal()
    (source,) = await principal.pending()
    selection = await principal.stored_selection(source.event_id)
    assert selection is not None
    client.room_send.reset_mock()
    model = AsyncMock(return_value="should not run")
    monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(model))
    selections = bot._interactive_selections
    record_turn = selections.deps.turn_store.record_pending_turn

    async def redact_then_record(record: TurnRecord) -> PendingTurn | None:
        await _redact_sdk_prompt(bot, target)
        result = await record_turn(record)
        assert result is not None
        assert bool(result.deleted_sources) is (target == _QUESTION)
        return result

    monkeypatch.setattr(selections.deps.turn_store, "record_pending_turn", redact_then_record)
    assert not await selections._execute_admitted_interactive_selection(
        client.rooms[_ROOM],
        selection=selection,
        facts=IngressFacts(
            physical_sender=_REQUESTER,
            physical_sender_is_human=True,
            source_kind=MESSAGE_SOURCE_KIND,
            lane_requester_id=_REQUESTER,
        ),
        source_event_id=source.event_id,
        response_target=selections._interactive_selection_target(_ROOM, selection),
        visible_event_ids=(),
        interactive_prompt_source_event_id="$turn",
    )
    await _assert_scrubbed_answer(bot, source.event_id)
    model.assert_not_awaited()
    client.room_send.assert_not_awaited()


async def _start_plugin_answer_reply(bot: AgentBot, client: AsyncMock) -> tuple[str, str, str]:
    """Start a plugin answer's reply with a pending source, confirmed placeholder, and open span."""
    await _project_sdk_prompt(bot, edited=True)
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "answered"
    principal = bot.journal_principal()
    (source,) = await principal.pending()
    selection = await principal.stored_selection(source.event_id)
    assert selection is not None
    selections = bot._interactive_selections
    response_target = selections._interactive_selection_target(_ROOM, selection)
    record = selections._selection_turn_record(
        selection,
        facts=IngressFacts(
            physical_sender=_REQUESTER,
            physical_sender_is_human=True,
            source_kind=MESSAGE_SOURCE_KIND,
            lane_requester_id=_REQUESTER,
        ),
        source_event_id=source.event_id,
        response_target=response_target,
    )
    placeholder, span_id = await bot._visible_responses.deliver_selection_acknowledgement(
        record,
        target=response_target,
        response_text="Thinking...",
        delivery_turn_id=source.event_id,
        ai_run_content={},
    )
    assert placeholder is not None
    assert span_id is not None
    assert client.room_send.await_args.kwargs["content"]["body"] == "Thinking..."
    ack = await principal.load_matrix_delivery(delivery_id=source.event_id, stage=WriteStage.INITIAL)
    assert ack is not None
    assert ack.acknowledged_event_id == placeholder
    await bot._reply_runtime.claim(
        sources=ResponseSources(
            pending_event_ids=(source.event_id,),
            logical_source_event_ids=(source.event_id,),
            discovery_event_ids=(_QUESTION,),
        ),
        room_id=_ROOM,
        thread_id=_THREAD,
        existing_event_id=placeholder,
        interactive_span_id=span_id,
    )
    reply = await principal.replies.for_event(placeholder)
    assert reply is not None
    assert (reply.state, reply.current_span_id) == (ReplyState.ACTIVE, span_id)
    return source.event_id, placeholder, reply.reply_id


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["$revision", _QUESTION], ids=["edit", "logical-question"])
async def test_first_sync_redaction_ends_a_plugin_reply_waiting_for_restart_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    """A takeover before sync must not strand an acknowledged Thinking reply when sync deletes its prompt."""
    path = tmp_path / "answers.sqlite3"
    store = EventJournalStore.open_sqlite(path)
    try:
        bot = _bot(tmp_path, journal_store=store)
        client = _serve(bot, _ROOM, _REQUESTER)
        source_event_id, placeholder, reply_id = await _start_plugin_answer_reply(bot, client)
    finally:
        await store.close()

    reopened = EventJournalStore.open_sqlite(path)
    try:
        restarted = _bot(tmp_path, journal_store=reopened)
        client = _serve(restarted, _ROOM, _REQUESTER)
        client.room_redact.return_value = nio.RoomRedactResponse(event_id="$remove-placeholder", room_id=_ROOM)
        await restarted._take_over_replies()
        principal = restarted.journal_principal()
        waiting = await principal.replies.load(reply_id)
        assert waiting is not None
        assert (waiting.state, waiting.current_span_id) == (ReplyState.ACTIVE, None)
        assert await principal.is_pending(source_event_id)

        await _redact_sdk_prompt(restarted, target)
        assert await principal.stored_selection(source_event_id) is None
        assert await principal.is_pending(source_event_id)

        model = AsyncMock(return_value="deleted prompt should not run")
        monkeypatch.setattr(response_runner, "stream_agent_response", streamed_answer(model))
        await restarted._journal_dispatcher.drain_once()
        await restarted._coalescing_gate.drain_all()
        await restarted._response_runner.inbox.wait_for_source_owned_inbox_responses()
        assert await wait_for_background_tasks(timeout=5, owner=restarted._runtime_view)
        await _assert_scrubbed_answer(restarted, source_event_id)
        client.room_redact.assert_awaited_once_with(_ROOM, placeholder, reason="Reply removed")
        cleaned = await principal.replies.load(reply_id)
        assert cleaned is not None
        assert (cleaned.state, cleaned.redaction_pending) == (ReplyState.GONE, ())
        model.assert_not_awaited()
        client.room_send.assert_not_awaited()
        assert await principal.pending() == ()
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_redacted_plugin_answer_leaves_approval_held_source_owned(tmp_path: Path) -> None:
    """Taking over an approval-held reply does not give prompt redaction ownership of its source."""
    bot = _bot(tmp_path)
    _serve(bot, _ROOM, _REQUESTER)
    await _project_sdk_prompt(bot, edited=True)
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "answered"
    principal = bot.journal_principal()
    (source,) = await principal.pending()
    continuation = await paused_for_approval(
        principal,
        approval_continuation(
            entity_name=bot.agent_name,
            room_id=_ROOM,
            thread_id=_THREAD,
            sources=ResponseSources(
                pending_event_ids=(source.event_id,),
                logical_source_event_ids=(source.event_id,),
                discovery_event_ids=(_QUESTION,),
            ),
        ),
    )
    assert continuation is not None
    await bot._take_over_replies()
    await _redact_sdk_prompt(bot, "$revision")
    assert await principal.stored_selection(source.event_id) is None
    assert await principal.is_pending(source.event_id)
    assert await principal.approvals.approval_continuation(continuation.approval_id) is not None
    assert await bot._reply_runtime.deletions_ended() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["$revision", _QUESTION], ids=["edit", "logical-question"])
async def test_redaction_leaves_a_running_plugin_answer_free_to_pause(tmp_path: Path, target: str) -> None:
    """Deleting the replay snapshot must not take a pending source away from its live reply span."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    source_event_id, placeholder, reply_id = await _start_plugin_answer_reply(bot, client)
    principal = bot.journal_principal()
    reply = await principal.replies.load(reply_id)
    assert reply is not None
    assert reply.state == ReplyState.ACTIVE
    assert reply.current_span_id is not None
    span = await principal.replies.span(reply.current_span_id)
    assert span is not None

    await _redact_sdk_prompt(bot, target)
    assert await principal.stored_selection(source_event_id) is None
    assert await principal.is_pending(source_event_id)
    continuation = await pause_shown_reply(
        principal,
        approval_continuation(
            entity_name=bot.agent_name,
            room_id=_ROOM,
            thread_id=_THREAD,
            response_event_id=placeholder,
            requester_id=_REQUESTER,
            sources=span.sources,
        ),
        span,
    )
    assert continuation is not None
    assert continuation.sources.pending_event_ids == (source_event_id,)
    paused = await principal.replies.load(reply_id)
    assert paused is not None
    assert paused.state == ReplyState.PAUSED


@pytest.mark.asyncio
async def test_config_reload_hook_can_fail_fast_and_retry_an_interactive_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real reload must finish even when one of its own hooks attempts to reserve admission."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    runtime = cast("ReadyRuntime", bot.orchestrator)
    gate = runtime.response_admission_gate
    assert not gate.closed
    examined: list[str] = []
    lookup = EventJournalStore.interactive_question_owner

    async def record_lookup(store: EventJournalStore, event_id: str) -> tuple[str, str] | None:
        examined.append(event_id)
        return await lookup(store, event_id)

    monkeypatch.setattr(EventJournalStore, "interactive_question_owner", record_lookup)
    refused: list[str] = []

    @hook("config:reloaded")
    async def answer_during_reload(_ctx: ConfigReloadedContext) -> None:
        assert gate.closed
        for event_id in (_QUESTION, "$missing"):
            with pytest.raises(RuntimeError, match="temporarily closed to new interactive answers"):
                await answer_interactive_question(event_id, 1, acting_user_id=_REQUESTER)
            refused.append(event_id)

    candidate = runtime.config.model_copy(update={"administrators": ["@admin:localhost"]})
    runtime.hook_registry_state.registry = runtime.hook_registry.with_callbacks((answer_during_reload,))

    async def apply(_old: Config, plan: ConfigUpdatePlan) -> bool:
        # Keep the bot and prompt; use the real coordinator and awaited observer dispatch.
        runtime.config = plan.new_config
        await runtime._emit_config_reloaded(plan, set())
        return True

    monkeypatch.setattr(runtime.config_reload, "apply_update_plan", apply)
    monkeypatch.setattr(
        runtime.config_reload,
        "load_config",
        Mock(return_value=ConfigLoad(candidate, "candidate", None, False)),
    )
    async with asyncio.timeout(2):
        assert await runtime.config_reload._update_config() is True
    assert refused == [_QUESTION, "$missing"]
    assert not examined
    client.joined_members.assert_not_awaited()
    assert not await bot.journal_principal().pending()
    assert not gate.closed
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).selected_value == "blue"
    assert examined == [_QUESTION]
    assert gate.in_flight_response_count == 0


def _wire_send_state(*events: object) -> _RoomStateResponse:
    create = {
        "type": "m.room.create",
        "state_key": "",
        "sender": "@creator:localhost",
        "event_id": "$create",
        "origin_server_ts": 1,
        "content": {"room_version": "12"},
    }
    response = _RoomStateResponse.from_dict([create, *events], _ROOM)
    assert isinstance(response, _RoomStateResponse)
    return response


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", ["m.room.power_levels", "m.room.encryption", "m.room.create", None])
async def test_answer_fails_closed_when_send_state_decoder_drops_an_event(
    tmp_path: Path,
    event_type: str | None,
) -> None:
    """An incomplete fallback state response must not turn missing authorization data into defaults."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    # The fallback decoder accepts the valid create, but drops this entry without wire fields.
    client.room_get_state.return_value = _wire_send_state({"type": event_type} if event_type is not None else None)
    with pytest.raises(RuntimeError, match="Unable to read live room send state"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_answer_can_use_fallback_state_when_only_unrelated_state_was_dropped(tmp_path: Path) -> None:
    """A dropped room topic does not make send authorization incomplete."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    client.room_get_state.return_value = _wire_send_state({"type": "m.room.topic"})
    assert (await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)).status == "answered"


@pytest.mark.asyncio
async def test_answer_fails_closed_for_invalid_v12_power_levels(tmp_path: Path) -> None:
    """An integer string is malformed in v12, even if it would otherwise allow the answer."""
    bot = _bot(tmp_path)
    client = _serve(bot, _ROOM, _REQUESTER)
    await _prompt(bot)
    _set_power(client, _ROOM, levels={"users_default": "50", "events_default": 50})
    with pytest.raises(RuntimeError, match="Unable to read live room send state"):
        await answer_interactive_question(_QUESTION, 1, acting_user_id=_REQUESTER)
    assert not await bot.journal_principal().pending()
    client.room_send.assert_not_awaited()
