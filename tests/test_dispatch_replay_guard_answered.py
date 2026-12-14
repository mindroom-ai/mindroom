"""Indexed, durable answer evidence for locked replay supersession."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, TypedDict

import pytest

from mindroom import reply_lifecycle as rl
from mindroom.event_journal import answered_turns, reply_messages
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.event_journal.replies import PreparedReplyRow
from mindroom.event_journal.sqlite_backend import SqliteBackend
from mindroom.response_sources import EligiblePrompt
from tests.journal_helpers import PlanRecorder, acknowledge_journal_answer, answer_journal_source, sqlite_plan_database

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore, PrincipalStore

ROOM = "!room:example.org"
THREAD = "$thread"
ALICE = "@alice:example.org"
PRINCIPAL = journal_principal_id("general", "@general:example.org")


class _Lookup(TypedDict):
    room_id: str
    thread_id: str
    requester_id: str
    speaker: str | None
    after_origin_server_ts: int
    source_event_ids: tuple[str, ...]


LOOKUP: _Lookup = {
    "room_id": ROOM,
    "thread_id": THREAD,
    "requester_id": ALICE,
    "speaker": None,
    "after_origin_server_ts": 20,
    "source_event_ids": ("$older",),
}


async def _admit(
    store: PrincipalStore,
    event_id: str,
    ts: int,
    *,
    room_id: str = ROOM,
    kind: EventKind = EventKind.MESSAGE,
    replaces: str | None = None,
    redacts: str | None = None,
    hydrate: bool = False,
) -> None:
    sender = "@steward:example.org" if kind is EventKind.ROUTE else ALICE
    content: dict[str, object] = {"msgtype": "m.text", "body": "A prompt"}
    if replaces is not None:
        content.update(
            {"m.relates_to": {"rel_type": "m.replace", "event_id": replaces}, "m.new_content": dict(content)},
        )
    projected = ProjectedEvent(event_id, room_id, THREAD, sender, ts, content, replaces, redacts)
    if hydrate:
        assert await store.install_hydrated_conversation(
            room_id=room_id,
            thread_id=THREAD,
            events=(projected,),
            complete=True,
            expected_membership_epoch=0,
        )
    else:
        await store.admit(
            InboundEvent(event_id, room_id, THREAD, kind, EventClass.ACTIONABLE, sender, ts, {"content": content}),
            projected if kind is not EventKind.ROUTE else None,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("original_order", ["before", "after", "hydration", "wrong-room"])
async def test_routed_answer_uses_earliest_receipt_and_human_timestamp(
    journal_store: EventJournalStore,
    original_order: str,
) -> None:
    """A route cannot manufacture a later receipt or timestamp for its human original."""
    store = journal_store.principal(PRINCIPAL)
    if original_order == "before":
        await _admit(store, "$human", 25)
    await _admit(store, "$older", 20)
    if original_order in {"after", "hydration"}:
        await _admit(store, "$human", 25, hydrate=original_order == "hydration")
    if original_order == "wrong-room":
        await _admit(store, "$human", 25, room_id="!different:example.org")
        await _admit(store, "$human", 25, hydrate=True)
    await _admit(store, "$route", 30, kind=EventKind.ROUTE)
    await answer_journal_source(
        store,
        prompt=EligiblePrompt("$route", "$human", "$human", ALICE, None, 25),
        room_id=ROOM,
        thread_id=THREAD,
    )
    assert await store.has_newer_answered_thread_prompt(**LOOKUP) is (original_order in {"after", "hydration"})
    assert not await store.has_newer_answered_thread_prompt(**{**LOOKUP, "after_origin_server_ts": 26})


@pytest.mark.asyncio
async def test_answer_requires_ack_current_revision_and_active_membership(
    journal_database: Callable[[], EventJournalStore],
) -> None:
    """Answers survive restart, but do not survive redaction, edits, or departure as proof."""
    database = journal_database()
    store = database.principal(PRINCIPAL)
    await _admit(store, "$older", 20)
    await _admit(store, "$next", 25)
    person = EligiblePrompt("$next", "$next", "$next", ALICE, None, 25)
    final = await answer_journal_source(store, prompt=person, room_id=ROOM, thread_id=THREAD, acknowledge=False)
    assert not await store.has_newer_answered_thread_prompt(**LOOKUP)
    await database.close()

    database = journal_database()
    store = database.principal(PRINCIPAL)
    await acknowledge_journal_answer(store, "$next")
    assert await store.has_newer_answered_thread_prompt(**LOOKUP)
    assert not await store.has_newer_answered_thread_prompt(**{**LOOKUP, "source_event_ids": ("$older", "$missing")})
    assert not await store.has_newer_answered_thread_prompt(**{**LOOKUP, "speaker": "@guest:example.org"})

    await _admit(store, "$latest", 30)
    latest = EligiblePrompt("$latest", "$latest", "$latest", ALICE, None, 30)
    await answer_journal_source(store, prompt=latest, room_id=ROOM, thread_id=THREAD)
    await _admit(store, "$redact", 32, kind=EventKind.REDACTION, redacts="$latest")
    assert await store.has_newer_answered_thread_prompt(**LOOKUP)
    await _admit(store, "$edit", 35, replaces="$next")
    assert not await store.has_newer_answered_thread_prompt(**LOOKUP)
    # A retry of an already committed FINAL cannot certify the revised prompt.
    await store.enqueue_reply_row(
        replace(final, eligible_prompts=(replace(person, revision_event_id="$edit"),)),
        PreparedReplyRow(payload={"body": "Another answer"}),
    )
    assert not await store.has_newer_answered_thread_prompt(**LOOKUP)

    # A fresh route that actually answered the selected revision restores the proof.
    await _admit(store, "$edited-route", 40, kind=EventKind.ROUTE)
    await answer_journal_source(
        store,
        prompt=EligiblePrompt("$edited-route", "$next", "$edit", ALICE, None, 25),
        room_id=ROOM,
        thread_id=THREAD,
    )
    assert await store.has_newer_answered_thread_prompt(**LOOKUP)
    # Exercise the absent-row epoch-zero case, the departure fence, and the following epoch.
    for sql, expected in (
        ("DELETE FROM room_membership", True),
        ("INSERT INTO room_membership VALUES (?, ?, 0, 1)", False),
        ("UPDATE room_membership SET membership_epoch = 1, departure_fenced = 0", False),
    ):
        await database.backend.write(lambda tx, sql=sql: tx.execute(sql, (PRINCIPAL, ROOM) if "?" in sql else ()))
        assert await store.has_newer_answered_thread_prompt(**LOOKUP) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("initial_event_id", "redacted_event_id"),
    [
        pytest.param("$visible-reply", "$visible-reply", id="visible-reply"),
        pytest.param("$visible-reply", "$answer-next", id="final-edit"),
        pytest.param(None, "$answer-next", id="no-bound-event"),
    ],
)
async def test_redacting_the_acknowledged_answer_revokes_supersession(
    journal_store: EventJournalStore,
    initial_event_id: str | None,
    redacted_event_id: str,
) -> None:
    """A redacted bot reply no longer proves the newer prompt was answered."""
    store = journal_store.principal(PRINCIPAL)
    await _admit(store, "$older", 20)
    await _admit(store, "$next", 25)
    request = await answer_journal_source(
        store,
        prompt=EligiblePrompt("$next", "$next", "$next", ALICE, None, 25),
        room_id=ROOM,
        thread_id=THREAD,
        initial_event_id=initial_event_id,
    )
    final = await store.load_matrix_delivery(delivery_id="$next", stage=rl.WriteStage.FINAL)
    assert final is not None
    assert final.acknowledged_event_id == "$answer-next"
    assert final.edits_event_id == initial_event_id
    if initial_event_id is None:
        # Exercise a completed, acknowledged delivery without a bound visible event in the reply row.
        await journal_store.backend.write(
            lambda tx: tx.execute("UPDATE reply_messages SET event_id = NULL WHERE reply_id = ?", (request.reply_id,)),
        )
    assert await store.has_newer_answered_thread_prompt(**LOOKUP)

    await _admit(store, "$redaction", 30, kind=EventKind.REDACTION, redacts=redacted_event_id)

    assert not await store.has_newer_answered_thread_prompt(**LOOKUP)


@pytest.mark.asyncio
async def test_old_answers_are_unknown_after_upgrade_and_forgetting_cascades(
    journal_database: Callable[[], EventJournalStore],
) -> None:
    """Upgrades add no retroactive proof, and deleting its owner also deletes new proof."""
    database = journal_database()
    store = database.principal(PRINCIPAL)
    await _admit(store, "$older", 20)
    await _admit(store, "$pre-upgrade", 25)
    await answer_journal_source(
        store,
        prompt=EligiblePrompt("$pre-upgrade", "$pre-upgrade", "$pre-upgrade", ALICE, None, 25),
        room_id=ROOM,
        thread_id=THREAD,
    )
    assert await store.has_newer_answered_thread_prompt(**LOOKUP)
    await database.backend.write(lambda tx: tx.execute("DROP TABLE reply_answered_prompts"))
    await database.close()

    upgraded = journal_database()
    store = upgraded.principal(PRINCIPAL)

    async def rows() -> tuple[str, ...]:
        return await upgraded.backend.read(
            lambda tx: tuple(row["span_id"] for row in tx.fetchall("SELECT span_id FROM reply_answered_prompts")),
        )

    assert not await rows()
    assert not await store.has_newer_answered_thread_prompt(**LOOKUP)
    if isinstance(upgraded.backend, SqliteBackend):
        fk = await upgraded.backend.read(lambda tx: tx.fetchone("PRAGMA foreign_keys"))
        assert fk is not None
        assert fk["foreign_keys"] == 1
    await _admit(store, "$post-upgrade", 30)
    final = await answer_journal_source(
        store,
        prompt=EligiblePrompt("$post-upgrade", "$post-upgrade", "$post-upgrade", ALICE, None, 30),
        room_id=ROOM,
        thread_id=THREAD,
    )
    assert await rows() == (final.span_id,)
    assert await upgraded.backend.write(
        lambda tx: reply_messages.forget_reply(tx, PRINCIPAL, before_ns=2**63 - 1, reply_id=final.reply_id),
    )
    assert not await rows()


@pytest.mark.parametrize("speaker", [None, "@speaker:example.org"])
def test_answered_query_seeks_thread_and_speaker(tmp_path: Path, speaker: str | None) -> None:
    """Neither speaker form may scan reply history to discover answer proof."""
    with sqlite_plan_database(tmp_path / "plan.db") as database:
        recorder = PlanRecorder(database)
        [plan] = recorder.record(
            lambda tx: answered_turns.has_newer_answered_thread_prompt(tx, PRINCIPAL, **{**LOOKUP, "speaker": speaker}),
        )
    proof = [
        step for step in plan.split(" | ") if step.startswith(("SEARCH p ", "SEARCH s ", "SEARCH r ", "SEARCH d "))
    ]
    assert proof[0].startswith("SEARCH p USING INDEX reply_answered_prompts_lookup"), plan
    assert "requester_id=? AND speaker=? AND logical_receipt_order>?" in proof[0], plan
