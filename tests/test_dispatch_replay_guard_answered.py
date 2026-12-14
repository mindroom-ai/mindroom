"""An interrupted replay is superseded only by durable proof of a newer answer."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest
import structlog

from mindroom.constants import ORIGINAL_SENDER_KEY, SOURCE_KIND_KEY, VISIBLE_ROUTER_VOICE_ECHO_KEY
from mindroom.dispatch_replay_guard import has_newer_answered_thread_turn
from mindroom.dispatch_source import (
    EXTERNAL_TRIGGER_SOURCE_KIND,
    HOOK_DISPATCH_SOURCE_KIND,
    MESSAGE_SOURCE_KIND,
    SCHEDULED_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    source_kind_from_content,
)
from mindroom.event_journal import answered_turns, turn_rows
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.event_journal.views import PendingTurnView
from mindroom.interactive_models import InteractivePrompt, interactive_prompt_content
from mindroom.reply_lifecycle import ReplyState
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.turn_record import TurnRecord
from tests.journal_helpers import PlanRecorder, answer_journal_source, sqlite_plan_database
from tests.support.turn_inputs import make_ingress_facts

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mindroom.event_journal.answered_turns import AnsweredTurnCursor
    from mindroom.event_journal.store import EventJournalStore, PrincipalStore
    from mindroom.turns.facts import IngressFacts

ROOM = "!room:example.org"
THREAD = "$thread-root"
ALICE = "@alice:example.org"
OLDER = "$older"
NEWER = "$newer"
MANAGED = "@steward:example.org"


async def _admit_answer_candidate(
    principal: PrincipalStore,
    *,
    event_id: str,
    sender: str,
    body: str,
    kind: EventKind,
    timestamp: int = 2_000,
    thread_id: str | None = THREAD,
    reply_to: str | None = None,
) -> None:
    content: dict[str, object] = {"body": body, "msgtype": "m.image" if kind is EventKind.MEDIA else "m.text"}
    if reply_to is not None:
        content["m.relates_to"] = {"m.in_reply_to": {"event_id": reply_to}}
    await principal.admit(
        InboundEvent(event_id, ROOM, thread_id, kind, EventClass.ACTIONABLE, sender, timestamp, {"content": content}),
        ProjectedEvent(
            event_id,
            ROOM,
            thread_id,
            sender,
            timestamp,
            content,
            replaces_event_id=None,
            redacts_event_id=None,
        )
        if kind in {EventKind.MESSAGE, EventKind.MEDIA}
        else None,
    )


def _classify_answer(sender: str, source: Mapping[str, object]) -> IngressFacts:
    content = source["content"]
    assert isinstance(content, dict)
    original = content.get(ORIGINAL_SENDER_KEY) if sender == MANAGED else None
    return replace(
        make_ingress_facts(
            sender,
            source_kind=(source_kind_from_content(content) or MESSAGE_SOURCE_KIND)
            if sender == MANAGED
            else MESSAGE_SOURCE_KIND,
            requester_user_id=original or sender,
            original_sender=original,
            original_sender_is_human=original is not None,
            sender_entity_name="router" if sender == MANAGED else None,
        ),
        physical_sender_is_human=sender != MANAGED,
    )


def _answer_payload(case: str) -> dict[str, object] | None:
    # An older binary recorded both notice varieties as successfully delivered, just as it did real answers.
    plain = {"msgtype": "m.text", "body": "visible reply"}
    if case == "answered":  # A workflow response can identify the run without a model.
        return {**plain, AI_RUN_METADATA_KEY: {"status": "completed", "run_id": "example-run"}}
    if case == "fixed-notice-send":
        return plain
    if case == "error-status":
        return {**plain, AI_RUN_METADATA_KEY: {"status": "error", "run_id": "example-run"}}
    if case in {"fixed-notice-edit", "answered-edit"}:
        ai_run: dict[str, object] = {"status": "completed", "model": {"config": "test-model"}}
        if case == "answered-edit":
            ai_run["run_id"] = "example-run"
        return {
            **plain,
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$placeholder"},
            "m.new_content": {**plain, AI_RUN_METADATA_KEY: ai_run},
        }
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "mutation"),
    [
        ("answered", ""),
        ("answered-edit", ""),
        ("fixed-notice-send", ""),
        ("fixed-notice-edit", ""),
        ("error-status", ""),
        ("unreadable-payload", "UPDATE matrix_delivery_outbox SET payload_json = '{'"),
        ("thread-root", ""),
        ("plain-reply", ""),
        ("plain-reply-to-root", ""),
        ("plain-reply-chain", ""),
        ("plain-reply-other-thread", ""),
        ("plain-reply-missing-parent", ""),
        (
            "plain-reply-edited",
            "UPDATE visible_messages SET revision_event_id = '$edit' WHERE logical_event_id = '$newer'",
        ),
        ("mixed-scope-batch", ""),
        ("routed", ""),
        ("routed-thread-root", ""),
        ("routed-outside-thread", ""),
        ("routed-older-original", ""),
        ("routed-equal-original", ""),
        ("unverified-route", "DELETE FROM reply_span_sources WHERE role = 'discovery'"),
        ("redacted-discovery", "INSERT INTO event_redactions VALUES ('general', '!room:example.org', '$original')"),
        ("ignored", ""),
        ("failed", "UPDATE reply_messages SET state = 'failed'"),
        ("cancelled", "UPDATE reply_messages SET state = 'cancelled'"),
        ("suppressed", "UPDATE reply_spans SET outcome = 'suppressed'"),
        ("unacknowledged", "UPDATE matrix_delivery_outbox SET acknowledged_event_id = NULL"),
        ("retired", "UPDATE matrix_delivery_outbox SET retired = 1"),
        ("stale-epoch", "UPDATE matrix_delivery_outbox SET membership_epoch = membership_epoch + 1"),
        ("failed-run", "UPDATE matrix_delivery_outbox SET result_json = '{\"run_succeeded\": false}'"),
        ("non-boolean-result", "UPDATE matrix_delivery_outbox SET result_json = '{\"run_succeeded\": 1}'"),
        ("other-thread", "UPDATE reply_messages SET thread_id = '$elsewhere'"),
        ("redacted", "INSERT INTO event_redactions VALUES ('general', '!room:example.org', '$newer')"),
        ("started-command", "UPDATE turns SET command_execution_started = TRUE"),
        ("goal", "UPDATE turn_sources SET disposition = 'goal'"),
        ("goal-resume", "UPDATE turn_sources SET disposition = 'goal_resume'"),
        ("other-requester", "UPDATE turns SET requester_id = '@bob:example.org'"),
        ("other-speaker", "UPDATE turn_sources SET speaker = '@bob:example.org'"),
        ("no-attribution", "UPDATE turn_sources SET sender = NULL"),
        ("equal", "UPDATE journal_events SET origin_server_ts = 1000"),
        ("older", "UPDATE journal_events SET origin_server_ts = 999"),
        ("expired", "UPDATE visible_messages SET content_json = NULL"),
        ("missing", "DELETE FROM visible_messages"),
        ("unreadable", "UPDATE visible_messages SET content_json = '{'"),
        ("voice-echo", ""),
        ("visible-relay", ""),
        (SCHEDULED_SOURCE_KIND, ""),
        (EXTERNAL_TRIGGER_SOURCE_KIND, ""),
        (HOOK_DISPATCH_SOURCE_KIND, ""),
        ("goal-text", ""),
        ("command-text", ""),
        ("claimed-command", ""),
        ("own-source", ""),
        ("db-error", ""),
    ],
    ids=lambda case: case if case and not case.startswith(("UPDATE", "INSERT", "DELETE")) else None,
)
async def test_answered_thread_turn_supersession(journal_store: EventJournalStore, case: str, mutation: str) -> None:
    """An ACK alone isn't enough: require successful delivery of the same requester's newer prompt."""
    turns = journal_store.turn_records("general")
    principal = journal_store.principal("general@alice")
    routed = case.startswith("routed") or case in {"unverified-route", "redacted-discovery"}
    automated = case in {SCHEDULED_SOURCE_KIND, EXTERNAL_TRIGGER_SOURCE_KIND, HOOK_DISPATCH_SOURCE_KIND}
    relay = case in {"voice-echo", "visible-relay"}
    managed = routed or automated or relay
    body = {"goal-text": "/goal resume", "command-text": "!help"}.get(case, "newer prompt")
    mixed = case == "mixed-scope-batch"
    plain_reply = case.startswith("plain-reply")
    event_id = THREAD if case == "thread-root" else NEWER
    discovery_id = THREAD if case == "routed-thread-root" else "$original"
    parent = THREAD if case == "plain-reply-to-root" else "$parent"
    await _admit_answer_candidate(
        principal,
        event_id=OLDER,
        sender=ALICE,
        body="older prompt",
        kind=EventKind.MESSAGE,
        timestamp=1_000,
    )
    if plain_reply and case != "plain-reply-missing-parent":
        await _admit_answer_candidate(
            principal,
            event_id=parent,
            sender=ALICE,
            body="threaded parent",
            kind=EventKind.MESSAGE,
            thread_id={"plain-reply-to-root": None, "plain-reply-other-thread": "$elsewhere"}.get(case, THREAD),
        )
    if case == "plain-reply-chain":
        await _admit_answer_candidate(
            principal,
            event_id="$middle",
            sender=ALICE,
            body="plain parent",
            kind=EventKind.MESSAGE,
            thread_id=None,
            reply_to=parent,
        )
        parent = "$middle"
    await _admit_answer_candidate(
        principal,
        event_id=event_id,
        sender=MANAGED if managed else ALICE,
        body=body,
        kind=EventKind.MEDIA if mixed else EventKind.ROUTE if routed else EventKind.MESSAGE,
        thread_id=None if mixed or plain_reply or case == "thread-root" else THREAD,
        reply_to=parent if plain_reply else None,
    )
    if mixed:
        # The reply was posted in the thread of the older caption, not of this separate top-level upload.
        await _admit_answer_candidate(
            principal,
            event_id="$caption",
            sender=ALICE,
            body="older caption",
            kind=EventKind.MESSAGE,
            timestamp=900,
        )
    if routed:
        await _admit_answer_candidate(
            principal,
            event_id=discovery_id,
            sender=ALICE,
            body=body,
            kind=EventKind.MESSAGE,
            timestamp={"routed-older-original": 900, "routed-equal-original": 1_000}.get(case, 1_500),
            thread_id=None if case in {"routed-thread-root", "routed-outside-thread"} else THREAD,
        )
    if case == "ignored":
        await turns.write(turn_rows.record_turn, TurnRecord.create([NEWER], requester_id=ALICE), room_id=ROOM)
        await principal.settle(NEWER)
    else:
        await answer_journal_source(
            principal,
            turns,
            event_id=event_id,
            room_id=ROOM,
            thread_id=THREAD,
            requester_id=ALICE,
            discovery_event_id=discovery_id if routed else None,
            other_event_ids=("$caption",) if mixed else (),
            payload=_answer_payload(case),
        )
    if automated or relay:
        content = {
            "body": body,
            SOURCE_KIND_KEY: case if automated else TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            ORIGINAL_SENDER_KEY: ALICE,
            VISIBLE_ROUTER_VOICE_ECHO_KEY: case == "voice-echo",
        }
        await turns.backend.write(
            lambda tx: tx.execute("UPDATE visible_messages SET content_json = ?", (json.dumps(content),)),
        )
    if mutation:
        await turns.backend.write(lambda tx: tx.execute(mutation))
    assert not await principal.is_pending(event_id)
    assert await has_newer_answered_thread_turn(
        agent_name="general",
        room_id=ROOM,
        thread_id=THREAD,
        event_id=OLDER,
        source_timestamp_ms=1_000,
        run_identity=(ALICE, None),
        source_event_ids=(OLDER, NEWER) if case == "own-source" else (OLDER,),
        pending_turns=AsyncMock(
            answered_thread_turn_sources_after=AsyncMock(side_effect=RuntimeError("journal unavailable")),
        )
        if case == "db-error"
        else principal,
        classify=_classify_answer,
        has_command_claim=AsyncMock(return_value=case == "claimed-command"),
        logger=structlog.get_logger("test"),
    ) is (
        case
        in {
            "answered",
            "answered-edit",
            "routed",
            "thread-root",
            "routed-thread-root",
            "plain-reply",
            "plain-reply-to-root",
            "plain-reply-chain",
        }
    )


@pytest.mark.asyncio
async def test_answered_text_selection_is_not_a_newer_prompt(journal_store: EventJournalStore) -> None:
    """An answered selection belongs to the question it consumed, not to another pending prompt."""
    agent = "@general:example.org"
    principal = journal_store.principal(journal_principal_id("general", agent))
    turns = journal_store.turn_records("general")
    await _admit_answer_candidate(
        principal,
        event_id=THREAD,
        sender=ALICE,
        body="first prompt",
        kind=EventKind.MESSAGE,
        timestamp=500,
        thread_id=None,
    )
    question_id, revision_id = "$question", "$question-edit"
    original = {"msgtype": "m.text", "body": "Preparing a question"}
    await principal.admit(
        InboundEvent(
            question_id,
            ROOM,
            THREAD,
            EventKind.MESSAGE,
            EventClass.CONTEXT_ONLY,
            agent,
            700,
            {"content": original},
        ),
        ProjectedEvent(question_id, ROOM, THREAD, agent, 700, original, replaces_event_id=None, redacts_event_id=None),
    )
    question = InteractivePrompt("general", "Choose an option", {"1": "one"}, {"1": "One"}, THREAD)
    content = {
        "msgtype": "m.text",
        "body": f"* {question.question_text}",
        "m.relates_to": {"rel_type": "m.replace", "event_id": question_id},
        "m.new_content": {"msgtype": "m.text", "body": question.question_text, **interactive_prompt_content(question)},
    }
    await principal.admit(
        InboundEvent(
            revision_id,
            ROOM,
            THREAD,
            EventKind.MESSAGE,
            EventClass.CONTEXT_ONLY,
            agent,
            750,
            {"content": content},
        ),
        ProjectedEvent(revision_id, ROOM, THREAD, agent, 750, content, replaces_event_id=None, redacts_event_id=None),
    )
    await _admit_answer_candidate(
        principal,
        event_id=OLDER,
        sender=ALICE,
        body="unrelated prompt",
        kind=EventKind.MESSAGE,
        timestamp=1_000,
    )
    selection_id = "$selection"
    await _admit_answer_candidate(principal, event_id=selection_id, sender=ALICE, body="1", kind=EventKind.MESSAGE)
    selection = await principal.claim_interactive_text(source_event_id=selection_id)
    assert selection is not None
    assert selection.question_event_id == question_id
    assert selection.selected_value == "one"
    await answer_journal_source(
        principal,
        turns,
        event_id=selection_id,
        room_id=ROOM,
        thread_id=THREAD,
        requester_id=ALICE,
        discovery_aliases=(selection.question_event_id,),
    )
    assert not await principal.is_pending(selection_id)
    # Settlement removes the live selection but leaves the one-shot consumption record.
    selections = await journal_store.backend.read(
        lambda tx: tx.fetchall("SELECT source_event_id FROM interactive_selections"),
    )
    assert not selections
    consumed = await journal_store.backend.read(
        lambda tx: tx.fetchone("SELECT revision_event_id, consumed_by_source_event_id FROM interactive_questions"),
    )
    assert consumed is not None
    assert consumed["consumed_by_source_event_id"] == selection_id
    assert consumed["revision_event_id"] == revision_id
    superseded = partial(
        has_newer_answered_thread_turn,
        agent_name="general",
        room_id=ROOM,
        thread_id=THREAD,
        event_id=OLDER,
        source_timestamp_ms=1_000,
        run_identity=(ALICE, None),
        source_event_ids=(OLDER,),
        pending_turns=principal,
        classify=_classify_answer,
        has_command_claim=AsyncMock(return_value=False),
        logger=structlog.get_logger("test"),
    )
    assert not await superseded()

    redaction_id = "$redaction"
    await principal.admit(
        InboundEvent(
            redaction_id,
            ROOM,
            None,
            EventKind.REDACTION,
            EventClass.ACTIONABLE,
            agent,
            2_500,
            {"redacts": revision_id},
        ),
        ProjectedEvent(
            redaction_id,
            ROOM,
            None,
            agent,
            2_500,
            {},
            replaces_event_id=None,
            redacts_event_id=revision_id,
            event_type="m.room.redaction",
        ),
    )
    assert not await journal_store.backend.read(lambda tx: tx.fetchall("SELECT 1 FROM interactive_questions"))
    reply = await principal.replies.for_sources((selection_id,))
    assert reply is not None
    assert reply.state is ReplyState.COMPLETED
    span = await principal.replies.span(reply.last_span_id)
    assert span is not None
    assert span.sources.discovery_event_ids == (question_id,)
    assert not await superseded()
    assert await principal.is_pending(OLDER)

    await _admit_answer_candidate(
        principal,
        event_id=NEWER,
        sender=ALICE,
        body="later prompt",
        kind=EventKind.MESSAGE,
        timestamp=3_000,
    )
    await answer_journal_source(principal, turns, event_id=NEWER, room_id=ROOM, thread_id=THREAD, requester_id=ALICE)
    assert await superseded()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("original_id", "original_thread", "reply_to", "superseded"),
    [
        pytest.param("$original", None, None, False, id="room-level-promotion"),
        pytest.param(THREAD, None, None, True, id="thread-root"),
        pytest.param("$original", THREAD, None, True, id="thread-message"),
        pytest.param("$original", None, THREAD, True, id="plain-reply-to-root"),
    ],
)
async def test_older_routed_prompt_must_have_been_authored_in_the_thread(
    journal_store: EventJournalStore,
    original_id: str,
    original_thread: str | None,
    reply_to: str | None,
    *,
    superseded: bool,
) -> None:
    """A steward's delivery target cannot make an unrelated top-level prompt part of a thread."""
    principal = journal_store.principal("general@alice")
    if reply_to is not None:
        await _admit_answer_candidate(
            principal,
            event_id=THREAD,
            sender=ALICE,
            body="thread root",
            kind=EventKind.MESSAGE,
            timestamp=500,
            thread_id=None,
        )
    await _admit_answer_candidate(
        principal,
        event_id=original_id,
        sender=ALICE,
        body="older prompt",
        kind=EventKind.MESSAGE,
        timestamp=1_000,
        thread_id=original_thread,
        reply_to=reply_to,
    )
    await _admit_answer_candidate(
        principal,
        event_id=OLDER,
        sender=MANAGED,
        body="older prompt",
        kind=EventKind.ROUTE,
        timestamp=1_500,
    )
    await _admit_answer_candidate(principal, event_id=NEWER, sender=ALICE, body="later prompt", kind=EventKind.MESSAGE)
    await answer_journal_source(
        principal,
        journal_store.turn_records("general"),
        event_id=NEWER,
        room_id=ROOM,
        thread_id=THREAD,
        requester_id=ALICE,
    )
    assert (
        await has_newer_answered_thread_turn(
            agent_name="general",
            room_id=ROOM,
            thread_id=THREAD,
            event_id=OLDER,
            source_timestamp_ms=1_500,
            run_identity=(ALICE, None),
            source_event_ids=(OLDER,),
            discovery_event_ids=(original_id,),
            routed_event_id=original_id,
            pending_turns=principal,
            classify=_classify_answer,
            has_command_claim=AsyncMock(return_value=False),
            logger=structlog.get_logger("test"),
        )
        is superseded
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("receipt_order", "sources", "discovery", "superseded"),
    [
        pytest.param((OLDER, NEWER), (OLDER,), (), True, id="prior-admitted"),
        pytest.param((NEWER, OLDER), (OLDER,), (), False, id="late-first-seen"),
        pytest.param((OLDER, NEWER, "$second"), (OLDER, "$second"), (), False, id="late-batch-source"),
        pytest.param((OLDER, NEWER, "$edit"), (OLDER, "$edit"), (), False, id="late-edit"),
        pytest.param((OLDER, "$edit", NEWER), (OLDER, "$edit"), (), True, id="prior-edit"),
        pytest.param((OLDER, NEWER), (OLDER, "$missing"), (), False, id="missing-required-source"),
        pytest.param((NEWER,), (OLDER,), (), False, id="unadmitted"),
        pytest.param((NEWER,), (), (), False, id="no-required-sources"),
        pytest.param((OLDER, NEWER), (OLDER,), ("$original",), True, id="hydrated-discovery"),
        pytest.param((OLDER, NEWER, "$original"), (OLDER,), ("$original",), False, id="late-discovery"),
    ],
)
async def test_answered_turn_requires_later_receipt_than_the_whole_prompt(
    journal_store: EventJournalStore,
    receipt_order: tuple[str, ...],
    sources: tuple[str, ...],
    discovery: tuple[str, ...],
    *,
    superseded: bool,
) -> None:
    """Authored time is the same in both orders; only journal admission proves the answer came later."""
    principal = journal_store.principal("general@alice")
    for event_id in receipt_order:
        await _admit_answer_candidate(
            principal,
            event_id=event_id,
            sender=ALICE,
            body="prompt",
            kind=EventKind.MESSAGE,
            timestamp=2_000 if event_id == NEWER else 1_000 if event_id == OLDER else 1_500,
        )
        if event_id == NEWER:
            await answer_journal_source(
                principal,
                journal_store.turn_records("general"),
                event_id=NEWER,
                room_id=ROOM,
                thread_id=THREAD,
                requester_id=ALICE,
            )

    page = await principal.answered_thread_turn_sources_after(
        agent_name="general",
        room_id=ROOM,
        thread_id=THREAD,
        requester_id=ALICE,
        speaker=None,
        after_origin_server_ts=1_500,
        source_event_ids=sources,
        discovery_event_ids=discovery,
    )
    assert tuple(source.event_id for source in page.sources) == ((NEWER,) if superseded else ())
    assert page.next_cursor is None


@pytest.mark.asyncio
async def test_answered_turn_guard_advances_past_pages_with_no_answer_proof(journal_store: EventJournalStore) -> None:
    """A full page of fixed notices cannot supersede the replay or hide an actual answer on a later page."""
    principal = journal_store.principal("general@alice")
    turns = journal_store.turn_records("general")
    await _admit_answer_candidate(
        principal,
        event_id=OLDER,
        sender=ALICE,
        body="older prompt",
        kind=EventKind.MESSAGE,
        timestamp=1_000,
    )
    # The fixed notices tie on authored time, so continuing past them also requires the receipt-order cursor.
    for event_id, timestamp, answer in (
        (NEWER, 2_000, "answered"),
        *((f"$notice-{index}", 3_000, "fixed-notice-edit") for index in range(4)),
    ):
        await _admit_answer_candidate(
            principal,
            event_id=event_id,
            sender=ALICE,
            body="newer prompt",
            kind=EventKind.MESSAGE,
            timestamp=timestamp,
        )
        await answer_journal_source(
            principal,
            turns,
            event_id=event_id,
            room_id=ROOM,
            thread_id=THREAD,
            requester_id=ALICE,
            payload=_answer_payload(answer),
        )
    query = AsyncMock(side_effect=partial(principal.answered_thread_turn_sources_after, limit=2))
    view = MagicMock(spec=PendingTurnView, wraps=principal, answered_thread_turn_sources_after=query)
    has_command_claim = AsyncMock(return_value=False)
    assert await has_newer_answered_thread_turn(
        agent_name="general",
        room_id=ROOM,
        thread_id=THREAD,
        event_id=OLDER,
        source_timestamp_ms=1_000,
        run_identity=(ALICE, None),
        source_event_ids=(OLDER,),
        pending_turns=view,
        classify=_classify_answer,
        has_command_claim=has_command_claim,
        logger=structlog.get_logger("test"),
    )
    assert query.await_count == 3
    has_command_claim.assert_awaited_once_with(NEWER)


@pytest.mark.parametrize("before", [None, (2_000, 42, "span:$example")], ids=["first-page", "later-page"])
def test_answered_turn_query_starts_at_completed_replies_in_the_thread(
    tmp_path: Path,
    before: AnsweredTurnCursor | None,
) -> None:
    """Do not scan the principal's source history to find replies in one conversation."""
    with sqlite_plan_database(tmp_path / "plan.db") as database:
        recorder = PlanRecorder(
            database,
            fetchone_result={"membership_epoch": 0, "departure_fenced": 0, "receipt_order": 1},
        )
        _epoch_plan, receipt_plan, answer_plan = recorder.record(
            lambda tx: answered_turns.answered_thread_turn_sources_after(
                tx,
                "general@alice",
                agent_name="general",
                room_id=ROOM,
                thread_id=THREAD,
                requester_id=ALICE,
                speaker=None,
                after_origin_server_ts=1_000,
                source_event_ids=(OLDER,),
                before=before,
            ),
        )
    assert "(principal_id=? AND event_id=?)" in receipt_plan, receipt_plan
    assert answer_plan.startswith("SEARCH reply USING INDEX reply_messages_completed_thread"), answer_plan
    assert (
        "SEARCH question USING COVERING INDEX sqlite_autoindex_interactive_questions_2 "
        "(principal_id=? AND consumed_by_source_event_id=?)" in answer_plan
    ), answer_plan
    assert any(
        step.startswith("SEARCH discovery USING COVERING INDEX sqlite_autoindex_reply_span_sources_")
        and step.endswith("(principal_id=? AND span_id=? AND role=?)")
        for step in answer_plan.split(" | ")
    ), answer_plan
