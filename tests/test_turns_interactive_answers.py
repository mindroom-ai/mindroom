"""A plugin answers an interactive question for a person, as their typed option number would."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock
from uuid import NAMESPACE_URL, uuid5

import nio
import pytest
import pytest_asyncio

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.config.main import Config
from mindroom.constants import INTERACTIVE_ANSWER_TARGET_KEY, ORIGINAL_SENDER_KEY, SOURCE_KIND_KEY
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.models import DepartureSource
from mindroom.matrix import client_delivery
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.plugin_api import InteractiveAnswerRefusedError, InteractiveAnswerResult, answer_interactive_question
from mindroom.tool_system.context_scope import bind_current_tool_call
from mindroom.tool_system.invocation import ToolCall
from mindroom.turns.interactive_answers import bind_interactive_answers
from tests.access_schema_support import joined_members_response
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.test_event_journal_store import ROOM, admit, admit_room_membership, edit, text

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore, PrincipalStore
    from mindroom.runtime_protocols import OrchestratorRuntime

pytestmark = pytest.mark.asyncio

_REQUESTER = "@human:test"
_ASKER = "@mindroom_code:localhost"
_THREAD = "$thread"
_OPTIONS = {"1": "fast", "2": "careful", "🚀": "fast", "🔍": "careful"}
_LABELS = {"1": "Fast", "2": "Careful", "🚀": "Fast", "🔍": "Careful"}


@pytest.fixture
def room_client() -> SimpleNamespace:
    """The client that posts answers, in a room the requester has joined."""
    room = nio.MatrixRoom(ROOM, "@mindroom_router:localhost")
    room.add_member(_REQUESTER, "Human", None)
    return SimpleNamespace(
        rooms={ROOM: room},
        joined_members=AsyncMock(return_value=joined_members_response(ROOM, _REQUESTER)),
    )


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Record each answer posted instead of sending it."""
    send = AsyncMock(return_value=DeliveredMatrixEvent("$answer", {}))
    monkeypatch.setattr(client_delivery, "send_message_outcome", send)
    return send


@pytest_asyncio.fixture
async def code(
    journal_store: EventJournalStore,
    room_client: SimpleNamespace,
    tmp_path: Path,
) -> AsyncIterator[PrincipalStore]:
    """Bind a runtime whose agent `code` may answer the requester, and return its journal."""
    config = Config.model_validate({"agents": {"code": {"display_name": "Code", "access": {"users": [_REQUESTER]}}}})
    runtime = SimpleNamespace(
        config=bind_runtime_paths(config, test_runtime_paths(tmp_path)),
        runtime_paths=test_runtime_paths(tmp_path),
        agent_reply_memberships=AgentReplyMembershipIndex(),
        event_journal_store=lambda: journal_store,
        agent_bots={"code": SimpleNamespace(running=True, client=SimpleNamespace(user_id=_ASKER))},
        room_poster=lambda _room_id: SimpleNamespace(client=room_client),
    )
    bind_interactive_answers(cast("OrchestratorRuntime", runtime))
    principal = journal_store.principal(journal_principal_id("code", _ASKER))
    await admit(principal, "$turn")
    try:
        yield principal
    finally:
        bind_interactive_answers(None)


async def _ask(
    store: PrincipalStore,
    question_event_id: str,
    *,
    agent: str = "code",
    sender: str = _ASKER,
    ts: int = 2_000,
    thread_id: str | None = _THREAD,
    replaces: str | None = None,
) -> None:
    """Admit and settle one question its agent asked in the thread."""
    content = text("Which approach?")
    content["io.mindroom.interactive"] = {
        "creator_agent": agent,
        "question_text": "Which approach?",
        "options": _OPTIONS,
        "option_labels": _LABELS,
        "source_event_id": "$turn",
    }
    if replaces is not None:
        content = edit(replaces, "Which approach?") | {"m.new_content": content}
    await admit(store, question_event_id, sender=sender, thread_id=thread_id, ts=ts, content=content)
    await store.settle(question_event_id)


async def test_an_answer_posts_the_option_number_for_the_person(code: PrincipalStore, sent: AsyncMock) -> None:
    """The answer is the bare digit in the question's thread, relayed for the person and mentioning the asker."""
    await _ask(code, "$question")

    result = await answer_interactive_question(
        "$question",
        revision_event_id="$question",
        acting_user_id=_REQUESTER,
        option=2,
    )

    assert result == InteractiveAnswerResult("submitted")
    sent.assert_awaited_once()
    room_id, content = sent.await_args.args[1:]
    assert room_id == ROOM
    assert content["body"] == "2"
    assert content["formatted_body"] == "Human chose 2: Careful"
    assert content["m.mentions"] == {"user_ids": [_ASKER]}
    assert content["m.relates_to"] == {
        "rel_type": "m.thread",
        "event_id": _THREAD,
        "is_falling_back": True,
        "m.in_reply_to": {"event_id": "$question"},
    }
    assert (content[SOURCE_KIND_KEY], content[ORIGINAL_SENDER_KEY]) == (TRUSTED_INTERNAL_RELAY_SOURCE_KIND, _REQUESTER)
    assert content[INTERACTIVE_ANSWER_TARGET_KEY] == {
        "question_event_id": "$question",
        "revision_event_id": "$question",
    }
    expected_transaction = uuid5(NAMESPACE_URL, f"mindroom-interactive-answer:$question:$question:{_REQUESTER}:2")
    assert sent.await_args.kwargs["transaction_id"] == str(expected_transaction)


async def test_unknown_and_answered_questions_post_nothing(code: PrincipalStore, sent: AsyncMock) -> None:
    """An unknown question is not found, and one already answered by its typed number reports that."""
    await _ask(code, "$question")
    await admit(code, "$typed", thread_id=_THREAD, content=text("1"), ts=2_500)
    assert await code.claim_interactive_text(source_event_id="$typed") is not None

    assert await answer_interactive_question(
        "$unknown",
        revision_event_id="$unknown",
        acting_user_id=_REQUESTER,
        option=1,
    ) == (InteractiveAnswerResult("not_found"))
    assert await answer_interactive_question(
        "$question",
        revision_event_id="$question",
        acting_user_id=_REQUESTER,
        option=1,
    ) == (InteractiveAnswerResult("already_answered"))
    sent.assert_not_awaited()


@pytest.mark.parametrize("option", [0, 3])
async def test_an_option_the_question_lacks_is_refused(code: PrincipalStore, sent: AsyncMock, option: int) -> None:
    """Only a number the question shows beside an option answers it."""
    await _ask(code, "$question")

    with pytest.raises(InteractiveAnswerRefusedError, match=f"no option {option}"):
        await answer_interactive_question(
            "$question",
            revision_event_id="$question",
            acting_user_id=_REQUESTER,
            option=option,
        )
    sent.assert_not_awaited()


async def test_an_option_must_be_an_int() -> None:
    """A bool or a digit string is not coerced."""
    for option in (True, "1"):
        with pytest.raises(TypeError, match="option must be an int"):
            await answer_interactive_question(
                "$question",
                revision_event_id="$question",
                acting_user_id=_REQUESTER,
                option=option,
            )  # type: ignore[arg-type]


async def test_an_answer_selects_its_own_question_while_older_ones_are_open(
    code: PrincipalStore,
    journal_store: EventJournalStore,
    sent: AsyncMock,
) -> None:
    """The relayed number names its question, so it selects that one; a plain typed number still selects the oldest."""
    await _ask(code, "$older", ts=1_500)
    await _ask(code, "$newer")
    other = journal_store.principal(journal_principal_id("research", "@mindroom_research:localhost"))
    await admit(other, "$turn")
    await _ask(other, "$research", agent="research", sender="@mindroom_research:localhost")

    assert await answer_interactive_question(
        "$newer",
        revision_event_id="$newer",
        acting_user_id=_REQUESTER,
        option=2,
    ) == (InteractiveAnswerResult("submitted"))
    content = sent.await_args.args[2]
    assert content[INTERACTIVE_ANSWER_TARGET_KEY] == {"question_event_id": "$newer", "revision_event_id": "$newer"}

    await admit(code, "$relayed", thread_id=_THREAD, content=content, ts=2_500)
    await admit(other, "$relayed", thread_id=_THREAD, content=content, ts=2_500)
    selection = await code.claim_interactive_text(source_event_id="$relayed")
    assert selection is not None
    assert (selection.question_event_id, selection.selected_value) == ("$newer", "careful")
    assert await other.claim_interactive_text(source_event_id="$relayed") is None

    await admit(code, "$typed", thread_id=_THREAD, content=text("1"), ts=2_600)
    typed = await code.claim_interactive_text(source_event_id="$typed")
    assert typed is not None
    assert typed.question_event_id == "$older"


@pytest.mark.parametrize(
    ("acting_user_id", "reason"),
    [("@mallory:test", "cannot answer the question in its room"), (_ASKER, "Only a person")],
    ids=["not-allowed", "agent"],
)
async def test_someone_who_cannot_answer_in_the_room_is_refused(
    code: PrincipalStore,
    sent: AsyncMock,
    acting_user_id: str,
    reason: str,
) -> None:
    """A person the agent does not answer, or an agent, cannot answer the question."""
    await _ask(code, "$question")

    with pytest.raises(InteractiveAnswerRefusedError, match=reason):
        await answer_interactive_question(
            "$question",
            revision_event_id="$question",
            acting_user_id=acting_user_id,
            option=1,
        )
    sent.assert_not_awaited()


async def test_a_person_who_left_the_room_is_refused(
    code: PrincipalStore,
    room_client: SimpleNamespace,
    sent: AsyncMock,
) -> None:
    """Access alone is not enough: the person must still be joined to the question's room."""
    await _ask(code, "$question")
    room_client.joined_members.return_value = joined_members_response(ROOM, "@someone:test")

    with pytest.raises(InteractiveAnswerRefusedError, match="cannot answer the question in its room"):
        await answer_interactive_question(
            "$question",
            revision_event_id="$question",
            acting_user_id=_REQUESTER,
            option=1,
        )
    sent.assert_not_awaited()


async def test_a_failed_send_raises(code: PrincipalStore, sent: AsyncMock) -> None:
    """The caller learns the answer was not posted, and the question stays open for a retry."""
    await _ask(code, "$question")
    sent.return_value = client_delivery.MatrixDeliveryFailure(
        client_delivery.MatrixDeliveryFailureKind.SEND_EXCEPTION,
        "down",
    )

    with pytest.raises(RuntimeError, match="could not be sent"):
        await answer_interactive_question(
            "$question",
            revision_event_id="$question",
            acting_user_id=_REQUESTER,
            option=1,
        )


async def test_answers_need_a_started_runtime_outside_tool_calls() -> None:
    """Before startup and from inside a tool call, nothing is answered."""
    with pytest.raises(RuntimeError, match="until MindRoom has started"):
        await answer_interactive_question(
            "$question",
            revision_event_id="$question",
            acting_user_id=_REQUESTER,
            option=1,
        )
    with (
        bind_current_tool_call(Mock(spec=ToolCall)),
        pytest.raises(RuntimeError, match="cannot be called from a tool call"),
    ):
        await answer_interactive_question(
            "$question",
            revision_event_id="$question",
            acting_user_id=_REQUESTER,
            option=1,
        )


async def test_only_the_current_revision_is_answerable(code: PrincipalStore, sent: AsyncMock) -> None:
    """An edit replaces the old buttons, even when the question and labels are unchanged."""
    await _ask(code, "$question")
    await _ask(code, "$revision", replaces="$question", ts=2_500)

    stale = await answer_interactive_question(
        "$question",
        revision_event_id="$question",
        acting_user_id=_REQUESTER,
        option=1,
    )
    assert stale.status == "not_found"
    sent.assert_not_awaited()
    current = await answer_interactive_question(
        "$question",
        revision_event_id="$revision",
        acting_user_id=_REQUESTER,
        option=1,
    )
    assert current.status == "submitted"
    assert sent.await_args.args[2][INTERACTIVE_ANSWER_TARGET_KEY]["revision_event_id"] == "$revision"


@pytest.mark.parametrize("reason", ["stopped", "left"])
async def test_question_of_an_unavailable_asker_is_not_found(
    code: PrincipalStore,
    journal_store: EventJournalStore,
    sent: AsyncMock,
    reason: str,
) -> None:
    """Only running agents with current room membership can own answerable questions."""
    if reason == "stopped":
        code = journal_store.principal(journal_principal_id("past", "@mindroom_past:localhost"))
        await admit(code, "$turn")
        await _ask(code, "$question", agent="past", sender="@mindroom_past:localhost")
    else:
        await _ask(code, "$question")
        await admit_room_membership(code, ROOM, "leave", source=DepartureSource.LOCAL)
    result = await answer_interactive_question(
        "$question",
        revision_event_id="$question",
        acting_user_id=_REQUESTER,
        option=1,
    )
    assert result.status == "not_found"
    sent.assert_not_awaited()


@pytest.mark.parametrize("encrypted", [False, True])
async def test_muted_requester_cannot_answer(
    code: PrincipalStore,
    room_client: SimpleNamespace,
    sent: AsyncMock,
    *,
    encrypted: bool,
) -> None:
    """Send power must belong to the joined person, not the account posting the relay."""
    await _ask(code, "$question")
    room = room_client.rooms[ROOM]
    room.encrypted = encrypted
    room.power_levels.events["m.room.encrypted" if encrypted else "m.room.message"] = 50
    with pytest.raises(InteractiveAnswerRefusedError, match="cannot send messages"):
        await answer_interactive_question(
            "$question",
            revision_event_id="$question",
            acting_user_id=_REQUESTER,
            option=1,
        )
    sent.assert_not_awaited()


async def test_contact_room_refuses_an_answer(code: PrincipalStore, sent: AsyncMock, tmp_path: Path) -> None:
    """A relay cannot answer in a contact room, including on behalf of an unrelated agent."""
    await _ask(code, "$question")
    contact = ContactRecord(
        id="contact",
        status="active",
        room_id=ROOM,
        reason="Discuss a project",
        requester=ContactParty(kind="agent", id="personal", owner="@owner:test"),
        target=ContactParty(kind="person", id=_REQUESTER, owner=_REQUESTER),
        origin_room_id="!origin:test",
        origin_thread_id=None,
        requester_side=ContactSide(),
        target_side=ContactSide(),
    )
    update_contacts(test_runtime_paths(tmp_path), lambda book: book.contacts.append(contact))
    with pytest.raises(InteractiveAnswerRefusedError, match="contact room"):
        await answer_interactive_question(
            "$question",
            revision_event_id="$question",
            acting_user_id=_REQUESTER,
            option=1,
        )
    sent.assert_not_awaited()


async def test_room_mode_answer_stays_in_the_room(code: PrincipalStore, sent: AsyncMock) -> None:
    """A question with no thread receives a room message and can select its numbered option."""
    await _ask(code, "$question", thread_id=None)
    result = await answer_interactive_question(
        "$question",
        revision_event_id="$question",
        acting_user_id=_REQUESTER,
        option=1,
    )
    assert result.status == "submitted"
    content = sent.await_args.args[2]
    assert "m.relates_to" not in content
    await admit(code, "$relayed", content=content, ts=2_500)
    selection = await code.claim_interactive_text(source_event_id="$relayed")
    assert selection is not None
    assert selection.question_event_id == "$question"
