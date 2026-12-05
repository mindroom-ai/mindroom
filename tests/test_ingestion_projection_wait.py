"""Projection backpressure must preserve durable admission and the receive loop."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest
from nio import TimelineEventProvenance
from nio.durable import RecordKind, SyncBatch, SyncRecord

from mindroom.delivery_gateway import DeliveryGateway
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.matrix_delivery import MatrixDeliveryWorker, RecoveryOutcome
from mindroom.event_journal.replies import PreparedReplyRow, ReplyRowRequest
from mindroom.matrix.durable_ingestion import _consume_one_ingestion_batch, run_ingestion_pump
from mindroom.reply_lifecycle import ReplyState
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.reply_presentation import Presentation
from mindroom.reply_scope import terminal_write
from tests.reply_span_helpers import reply_span
from tests.test_bot_ready_hook import _agent_bot
from tests.test_durable_ingestion_admission import ACCOUNT as ACCOUNT_ID
from tests.test_durable_ingestion_admission import ROOM as ROOM_ID
from tests.test_durable_ingestion_admission import ScriptedSession, message
from tests.test_durable_ingestion_admission import Session as _AdapterSession
from tests.test_event_journal_store import (
    _interactive_selection_rows,
    admit,
    interactive_edit,
    interactive_prompt,
    projection,
    reaction_content,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.event_journal.models import MatrixDelivery
    from mindroom.event_journal.projection import ProjectedEvent
    from mindroom.event_journal.store import EventJournalStore, PrincipalStore


CONSUMER_GENERATION = UUID(int=1)
STREAM_ID = UUID(int=2)
SENDER = "@alice:example.org"


async def _projection_case(
    store: EventJournalStore,
    *,
    attempt_edit: bool = True,
    prompt_thread_id: str | None = None,
) -> tuple[PrincipalStore, dict[str, object], SyncBatch]:
    principal_id = journal_principal_id("agent", ACCOUNT_ID)
    principal = store.principal(principal_id)
    await principal.load_or_create_ingestion_consumer(new_generation=CONSUMER_GENERATION)
    await principal.bind_ingestion_stream(generation=CONSUMER_GENERATION, stream_id=STREAM_ID)
    await admit(principal, "$turn", sender=SENDER)
    await admit(
        principal,
        "$prompt",
        sender=ACCOUNT_ID,
        content=interactive_prompt("Old?", "old", source_event_id="$turn"),
        thread_id=prompt_thread_id,
        ts=2_000,
    )
    edit = interactive_edit("$prompt", "New?", "new", source_event_id="$turn")
    if attempt_edit:
        await principal.enqueue_matrix_delivery(
            delivery_id="$edit",
            stage=DeliveryStage.FINAL,
            room_id=ROOM_ID,
            thread_id=prompt_thread_id,
            payload=edit,
            edits_event_id="$prompt",
        )
        await principal.claim_matrix_delivery(delivery_id="$edit", stage=DeliveryStage.FINAL)
    batch = SyncBatch(
        STREAM_ID,
        1,
        (
            SyncRecord(
                RecordKind.TIMELINE,
                ROOM_ID,
                {
                    "type": "m.reaction",
                    "event_id": "$reaction",
                    "sender": SENDER,
                    "origin_server_ts": 3_000,
                    "content": {
                        "m.relates_to": {
                            "rel_type": "m.annotation",
                            "event_id": "$prompt",
                            "key": "1",
                        },
                    },
                },
                provenance=TimelineEventProvenance.RECOVERED,
            ),
        ),
    )
    return principal, edit, batch


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_pump_waits_for_projection_without_committing_or_spinning(  # noqa: PLR0915 - one causal admission/projection sequence
    journal_database: Callable[[], EventJournalStore],
    *,
    cancel: bool,
) -> None:
    store = journal_database()
    principal, edit, batch = await _projection_case(store, prompt_thread_id="$thread")
    principal_id = journal_principal_id("agent", ACCOUNT_ID)
    session = _AdapterSession(batch)
    blocked = asyncio.Event()
    projected = asyncio.Event()
    idle = asyncio.Event()
    waits = 0
    wakes = []

    async def wait_for_projection(_room_id: str | None = None) -> None:
        nonlocal waits
        waits += 1
        blocked.set()
        await projected.wait()

    async def wait_for_work() -> None:
        idle.set()
        await asyncio.Event().wait()

    pumping = asyncio.create_task(
        run_ingestion_pump(
            session,
            principal,
            account_id=ACCOUNT_ID,
            wait_for_work=wait_for_work,
            wake_semantic_dispatch=lambda: wakes.append(None),
            wait_for_delivery_projection=wait_for_projection,
        ),
    )
    try:
        entered = asyncio.create_task(blocked.wait())
        done, _ = await asyncio.wait((entered, pumping), timeout=2, return_when=asyncio.FIRST_COMPLETED)
        assert entered in done, f"projection wait was not reached: {pumping.exception() if pumping.done() else None}"
        await entered
        assert await principal.load_event("$reaction") is None
        assert await _interactive_selection_rows(store) == []
        frontier = await store.backend.read(
            lambda tx: tx.fetchone(
                "SELECT next_sequence FROM matrix_sync_consumers WHERE principal_id = ?",
                (principal_id,),
            ),
        )
        assert frontier is not None
        assert frontier["next_sequence"] == 1
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert waits == 1
        assert len(session.next_calls) == 1
        assert session.acked == []
        assert session.batch is batch
        if cancel:
            pumping.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(pumping, timeout=1)
            assert session.batch is batch
            assert session.acked == []
            return
        await principal.acknowledge_matrix_delivery(
            delivery_id="$edit",
            stage=DeliveryStage.FINAL,
            event_id="$edit-event",
            delivered_projections=(projection("$edit-event", sender=ACCOUNT_ID, ts=2_500, content=edit),),
        )
        projected.set()
        await asyncio.wait_for(idle.wait(), timeout=2)
        assert session.acked == [batch]
        assert wakes == [None]
        selections = await _interactive_selection_rows(store)
        assert [(row["source_event_id"], row["revision_event_id"]) for row in selections] == [
            ("$reaction", "$edit-event"),
        ]
        await admit(
            principal,
            "$later-edit",
            sender=ACCOUNT_ID,
            ts=4_000,
            content=interactive_edit("$prompt", "Later?", "later", source_event_id="$turn"),
        )
        selection = await principal.claim_interactive_reaction(source_event_id="$reaction")
        assert selection is not None
        assert (selection.question_text, selection.selected_value) == ("New?", "new")
    finally:
        pumping.cancel()
        with suppress(asyncio.CancelledError):
            await pumping


@pytest.mark.asyncio
async def test_a_pass_with_unresolved_prompt_delivery_does_not_block_other_rooms(
    journal_database: Callable[[], EventJournalStore],
) -> None:
    store = journal_database()
    principal, _, first = await _projection_case(store)
    await store.close()
    reopened = journal_database()
    principal = reopened.principal(principal.principal_id)
    answer = message("$answer")
    answer.source["content"] = {"msgtype": "m.text", "body": "1"}
    other = replace(answer, room_id="!other:example.org", source=answer.source | {"event_id": "$other"})
    batches = [first, SyncBatch(STREAM_ID, 2, (other,)), SyncBatch(STREAM_ID, 3, (answer,))]
    session = ScriptedSession(batches)
    passes: list[int] = []

    async def wait_for_projection(_room_id: str | None = None) -> None:
        acked = len(session.acked)
        assert acked not in passes, "waited for delivery projection twice for the same batch"
        passes.append(acked)

    pumping = asyncio.create_task(
        run_ingestion_pump(
            session,
            principal,
            account_id=ACCOUNT_ID,
            wait_for_work=session.wait_for_work,
            wake_semantic_dispatch=lambda: None,
            wait_for_delivery_projection=wait_for_projection,
        ),
    )
    try:
        await asyncio.wait_for(session.idle.wait(), timeout=5)
    finally:
        pumping.cancel()
        with suppress(asyncio.CancelledError):
            await pumping
    assert session.acked == batches
    assert passes == [0, 2]
    await reopened.close()
    after_restart = journal_database().principal(principal.principal_id)
    assert await after_restart.is_pending("$reaction")
    assert await after_restart.is_pending("$other")
    assert await after_restart.is_pending("$answer")
    assert await after_restart.claim_interactive_reaction(source_event_id="$reaction") is None
    assert await after_restart.claim_interactive_text(source_event_id="$answer") is None
    followup = _AdapterSession(SyncBatch(STREAM_ID, 4, (message("$followup"),)))
    facts = await _consume_one_ingestion_batch(followup, after_restart, account_id=ACCOUNT_ID)
    assert facts is not None
    assert facts.receipt_new


@pytest.mark.asyncio
async def test_ordinary_edit_does_not_delay_interactive_admission(
    journal_database: Callable[[], EventJournalStore],
) -> None:
    principal, _, batch = await _projection_case(journal_database(), attempt_edit=False)
    await principal.enqueue_matrix_delivery(
        delivery_id="$normal-edit",
        stage=DeliveryStage.FINAL,
        room_id=ROOM_ID,
        thread_id=None,
        payload={"msgtype": "m.text", "body": "Plain reply"},
        edits_event_id="$normal-reply",
    )
    assert await principal.claim_matrix_delivery(delivery_id="$normal-edit", stage=DeliveryStage.FINAL) is not None

    session = _AdapterSession(batch)
    await _consume_one_ingestion_batch(session, principal, account_id=ACCOUNT_ID)

    assert session.acked == [batch]
    selection = await principal.claim_interactive_reaction(source_event_id="$reaction")
    assert selection is not None
    assert selection.selected_value == "old"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_kind", "answer_thread_id", "delivery_thread_id", "create"),
    [
        ("reaction", "$thread-a", "$thread-a", False),
        ("reaction", "$thread-a", "$thread-a", True),
        ("text", "$thread-b", "$thread-a", False),
        ("text", "$thread-a", "$thread-a", False),
        ("text", None, "$thread-a", False),
        ("text", "$thread-b", "$thread-b", False),
    ],
    ids=[
        "reaction-edit",
        "reaction-create",
        "other-thread",
        "same-thread-newer-edit",
        "main-timeline",
        "edit-thread-mismatch",
    ],
)
async def test_unrelated_prompt_delivery_does_not_delay_selection(
    journal_database: Callable[[], EventJournalStore],
    source_kind: str,
    answer_thread_id: str | None,
    delivery_thread_id: str,
    *,
    create: bool,
) -> None:
    principal, edit, batch = await _projection_case(
        journal_database(),
        attempt_edit=False,
        prompt_thread_id="$thread-a",
    )
    await admit(
        principal,
        "$other-prompt",
        sender=ACCOUNT_ID,
        thread_id=answer_thread_id,
        ts=1_500,
        content=interactive_prompt("Other?", "other", source_event_id="$turn"),
    )
    await principal.enqueue_matrix_delivery(
        delivery_id="$pending",
        stage=DeliveryStage.FINAL,
        room_id=ROOM_ID,
        thread_id=delivery_thread_id,
        payload=interactive_prompt("Pending?", "pending", source_event_id="$turn") if create else edit,
        edits_event_id=None if create else "$prompt",
    )
    assert await principal.claim_matrix_delivery(delivery_id="$pending", stage=DeliveryStage.FINAL) is not None

    if source_kind == "reaction":
        (record,) = batch.records
        record = replace(record, source=record.source | {"content": reaction_content("$other-prompt", "1")})
        claim = principal.claim_interactive_reaction
    else:
        record = message("$answer")
        content: dict[str, object] = {"msgtype": "m.text", "body": "1"}
        if answer_thread_id is not None:
            content["m.relates_to"] = {"rel_type": "m.thread", "event_id": answer_thread_id}
        record.source["content"] = content
        claim = principal.claim_interactive_text
    batch = replace(batch, records=(record,))
    session = _AdapterSession(batch)
    await _consume_one_ingestion_batch(session, principal, account_id=ACCOUNT_ID)

    assert session.acked == [batch]
    selection = await claim(source_event_id=str(record.source["event_id"]))
    assert selection is not None
    assert selection.selected_value == "other"


@pytest.mark.asyncio
async def test_stale_idle_recovery_signal_does_not_bypass_fresh_projection(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    bot = _agent_bot(tmp_path)
    with patch.object(bot, "_recover_unacknowledged_matrix_deliveries", AsyncMock(return_value=True)):
        bot._schedule_delivery_recovery()
        prior = bot._delivery_recovery_task
        assert prior is not None
        await asyncio.wait_for(prior, timeout=2)
    assert bot._delivery_recovery_task is None
    assert bot._delivery_projection_progress.is_set()

    principal, edit, batch = await _projection_case(journal_database())
    session = ScriptedSession([batch])
    entered = asyncio.Event()
    release = asyncio.Event()

    async def recover() -> bool:
        entered.set()
        await release.wait()
        await principal.acknowledge_matrix_delivery(
            delivery_id="$edit",
            stage=DeliveryStage.FINAL,
            event_id="$edit-event",
            delivered_projections=(projection("$edit-event", sender=ACCOUNT_ID, ts=2_500, content=edit),),
        )
        return True

    with patch.object(bot, "_recover_unacknowledged_matrix_deliveries", AsyncMock(side_effect=recover)):
        pumping = asyncio.create_task(
            run_ingestion_pump(
                session,
                principal,
                account_id=ACCOUNT_ID,
                wait_for_work=session.wait_for_work,
                wake_semantic_dispatch=lambda: None,
                wait_for_delivery_projection=bot._wait_for_delivery_projection,
            ),
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            await asyncio.sleep(0)
            assert not bot._delivery_projection_progress.is_set()
            assert not await principal.is_pending("$reaction")
            release.set()
            await asyncio.wait_for(session.idle.wait(), timeout=2)
            selection = await principal.claim_interactive_reaction(source_event_id="$reaction")
            assert selection is not None
            assert selection.selected_value == "new"
        finally:
            pumping.cancel()
            with suppress(asyncio.CancelledError):
                await pumping
            release.set()
            if bot._delivery_recovery_task is not None:
                await asyncio.wait_for(bot._delivery_recovery_task, timeout=2)


@pytest.mark.asyncio
async def test_bot_projection_wait_reuses_recovery_and_shields_pump_cancellation(tmp_path: Path) -> None:
    bot = _agent_bot(tmp_path)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def recover() -> bool:
        entered.set()
        await release.wait()
        return True

    with patch.object(bot, "_recover_unacknowledged_matrix_deliveries", AsyncMock(side_effect=recover)):
        bot._schedule_delivery_recovery()
        await asyncio.wait_for(entered.wait(), timeout=2)
        recovery_task = bot._delivery_recovery_task
        assert recovery_task is not None
        waiting = asyncio.create_task(bot._wait_for_delivery_projection())
        try:
            await asyncio.sleep(0)
            assert bot._delivery_recovery_task is recovery_task
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(waiting, timeout=1)
            assert not recovery_task.done()
            release.set()
            await asyncio.wait_for(recovery_task, timeout=2)
        finally:
            release.set()
            waiting.cancel()
            with suppress(asyncio.CancelledError):
                await waiting


@pytest.mark.asyncio
async def test_recovery_skip_waits_for_the_live_prompt_edit_to_project(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A live ACK must wake the pump without waiting for recovery to retry.
    monkeypatch.setattr("mindroom.bot._DELIVERY_RECOVERY_RETRY_INITIAL_DELAY_SECONDS", 30.0)
    bot = _agent_bot(tmp_path)
    monkeypatch.setattr(bot, "_settle_reply_debt_later", lambda _reply_id: None)
    principal, edit, batch = await _projection_case(journal_database(), attempt_edit=False)
    session = ScriptedSession([batch])
    observing, release, rechecked = asyncio.Event(), asyncio.Event(), asyncio.Event()
    outcomes: list[RecoveryOutcome] = []

    async def observe(_delivery: MatrixDelivery, event_id: str) -> tuple[ProjectedEvent, ...]:
        observing.set()
        await release.wait()
        return (projection(event_id, sender=ACCOUNT_ID, ts=2_500, content=edit),)

    worker = MatrixDeliveryWorker(
        store=principal,
        send=AsyncMock(return_value="$edit-event"),
        observe_delivered=observe,
        reply_row_resolved=bot._reply_row_resolved,
    )

    async def recover() -> RecoveryOutcome:
        outcome = await worker.recover()
        outcomes.append(outcome)
        return outcome

    async def wait_for_projection(room_id: str | None = None) -> bool:
        if outcomes:
            rechecked.set()
        return await bot._wait_for_delivery_projection(room_id)

    async def wait_for_work() -> None:
        rechecked.set()
        await session.wait_for_work()

    async def deliver() -> None:
        async with reply_span(
            principal,
            source_event_id="$turn",
            room_id=ROOM_ID,
            placeholder_event_id="$prompt",
        ) as handle:
            await worker.deliver_reply_row(
                ReplyRowRequest(
                    reply_id=handle.reply_id,
                    span_id=handle.span_id,
                    decide=terminal_write(handle, Presentation(), state=ReplyState.COMPLETED).decide,
                    stage=DeliveryStage.FINAL,
                ),
                PreparedReplyRow(payload=edit),
                on_enqueued=lambda row: handle.note(row.applied),
            )

    async def pump() -> None:
        await observing.wait()
        await run_ingestion_pump(
            session,
            principal,
            account_id=ACCOUNT_ID,
            wait_for_work=wait_for_work,
            wake_semantic_dispatch=lambda: None,
            wait_for_delivery_projection=wait_for_projection,
        )

    monkeypatch.setattr(DeliveryGateway, "recover_deliveries", AsyncMock(side_effect=recover))
    live, pumping = asyncio.create_task(deliver()), asyncio.create_task(pump())
    try:
        await asyncio.wait_for(rechecked.wait(), timeout=5)
        assert session.acked == []
        [outcome] = outcomes
        assert outcome.busy_attempted_prompt_rooms == {ROOM_ID}
        assert not outcome.complete

        release.set()
        await asyncio.wait_for(session.idle.wait(), timeout=5)
        selection = await principal.claim_interactive_reaction(source_event_id="$reaction")
        assert selection is not None
        assert selection.selected_value == "new"
    finally:
        release.set()
        pumping.cancel()
        with suppress(asyncio.CancelledError):
            await pumping
        await asyncio.wait_for(live, timeout=5)
        bot._runtime_view.begin_draining()
        bot._delivery_recovery_wake.set()
        if bot._delivery_recovery_task is not None:
            await asyncio.wait_for(bot._delivery_recovery_task, timeout=5)


@pytest.mark.asyncio
async def test_live_upload_in_another_room_does_not_block_ingestion(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mindroom.bot._DELIVERY_RECOVERY_RETRY_INITIAL_DELAY_SECONDS", 30.0)
    bot = _agent_bot(tmp_path)
    principal, _, blocked = await _projection_case(journal_database())
    await principal.enqueue_matrix_delivery(
        delivery_id="$upload",
        stage=DeliveryStage.FINAL,
        room_id="!upload:example.org",
        thread_id=None,
        response_intent={"content": {"msgtype": "m.text", "body": "Needs a sidecar"}},
    )
    following = SyncBatch(STREAM_ID, 2, (replace(message("$later"), room_id="!later:example.org"),))
    session = ScriptedSession([blocked, following])
    uploading, release = asyncio.Event(), asyncio.Event()
    outcomes: list[RecoveryOutcome] = []

    async def prepare(_delivery: MatrixDelivery, **_options: object) -> bool:
        uploading.set()
        await release.wait()
        return False

    worker = MatrixDeliveryWorker(
        store=principal,
        send=AsyncMock(side_effect=OSError("prompt edit still unavailable")),
        prepare_before_claim=prepare,
    )

    async def recover() -> RecoveryOutcome:
        outcome = await worker.recover()
        outcomes.append(outcome)
        return outcome

    async def pump() -> None:
        await uploading.wait()
        await run_ingestion_pump(
            session,
            principal,
            account_id=ACCOUNT_ID,
            wait_for_work=session.wait_for_work,
            wake_semantic_dispatch=lambda: None,
            wait_for_delivery_projection=bot._wait_for_delivery_projection,
        )

    monkeypatch.setattr(DeliveryGateway, "recover_deliveries", AsyncMock(side_effect=recover))
    live = asyncio.create_task(worker.flush(delivery_id="$upload", stage=DeliveryStage.FINAL))
    pumping = asyncio.create_task(pump())
    try:
        await asyncio.wait_for(session.idle.wait(), timeout=5)
        assert session.acked == [blocked, following]
        assert not live.done()
        [outcome] = outcomes
        assert {(item.delivery_id, item.stage) for item in outcome.unsent} == {
            ("$edit", DeliveryStage.FINAL),
            ("$upload", DeliveryStage.FINAL),
        }
        assert not outcome.busy_attempted_prompt_rooms
        assert await principal.claim_interactive_reaction(source_event_id="$reaction") is None
    finally:
        release.set()
        pumping.cancel()
        with suppress(asyncio.CancelledError):
            await pumping
        await asyncio.wait_for(live, timeout=5)
        bot._runtime_view.begin_draining()
        bot._delivery_recovery_wake.set()
        if bot._delivery_recovery_task is not None:
            await asyncio.wait_for(bot._delivery_recovery_task, timeout=5)


@pytest.mark.asyncio
async def test_bypass_keeps_another_rooms_prompt_unresolved_in_the_same_batch(
    journal_database: Callable[[], EventJournalStore],
) -> None:
    principal, _, batch = await _projection_case(journal_database())
    other_room = "!other:example.org"
    await admit(principal, "$other-turn", room_id=other_room, sender=SENDER)
    prompt = interactive_prompt("Other?", "other", source_event_id="$other-turn")
    await principal.enqueue_matrix_delivery(
        delivery_id="$other-turn",
        stage=DeliveryStage.FINAL,
        room_id=other_room,
        thread_id=None,
        payload=prompt,
    )
    assert await principal.claim_matrix_delivery(delivery_id="$other-turn", stage=DeliveryStage.FINAL) is not None
    (reaction,) = batch.records
    other_reaction = replace(
        reaction,
        room_id=other_room,
        source=reaction.source
        | {
            "event_id": "$other-reaction",
            "content": reaction_content("$other-prompt", "1"),
        },
    )
    batch = replace(batch, records=(reaction, other_reaction))
    session = ScriptedSession([batch])
    waited_rooms: list[str | None] = []

    async def wait_for_projection(room_id: str | None) -> bool:
        waited_rooms.append(room_id)
        if room_id != other_room:
            return True
        await principal.acknowledge_matrix_delivery(
            delivery_id="$other-turn",
            stage=DeliveryStage.FINAL,
            event_id="$other-prompt",
            delivered_projections=(projection("$other-prompt", room_id=other_room, sender=ACCOUNT_ID, content=prompt),),
        )
        return False

    pumping = asyncio.create_task(
        run_ingestion_pump(
            session,
            principal,
            account_id=ACCOUNT_ID,
            wait_for_work=session.wait_for_work,
            wake_semantic_dispatch=lambda: None,
            wait_for_delivery_projection=wait_for_projection,
        ),
    )
    try:
        await asyncio.wait_for(session.idle.wait(), timeout=5)
    finally:
        pumping.cancel()
        with suppress(asyncio.CancelledError):
            await pumping
    assert session.acked == [batch]
    assert waited_rooms == [ROOM_ID, other_room]
    assert await principal.claim_interactive_reaction(source_event_id="$reaction") is None
    selection = await principal.claim_interactive_reaction(source_event_id="$other-reaction")
    assert selection is not None
    assert selection.selected_value == "other"


@pytest.mark.asyncio
async def test_failed_recovery_pass_does_not_authorize_bypass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bot = _agent_bot(tmp_path)
    monkeypatch.setattr(DeliveryGateway, "recover_deliveries", AsyncMock(side_effect=OSError("journal unavailable")))
    try:
        assert await asyncio.wait_for(bot._wait_for_delivery_projection(), timeout=5) is False
    finally:
        bot._runtime_view.begin_draining()
        bot._delivery_recovery_wake.set()
        if bot._delivery_recovery_task is not None:
            await asyncio.wait_for(bot._delivery_recovery_task, timeout=5)


@pytest.mark.asyncio
async def test_projected_reaction_settles_while_unrelated_outbox_debt_keeps_retrying(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Prove progress during backoff without imposing a subsecond DB deadline.
    monkeypatch.setattr("mindroom.bot._DELIVERY_RECOVERY_RETRY_INITIAL_DELAY_SECONDS", 30.0)
    store = journal_database()
    principal, edit, batch = await _projection_case(store)
    await principal.enqueue_matrix_delivery(
        delivery_id="$unrelated",
        stage=DeliveryStage.FINAL,
        room_id="!other:example.org",
        thread_id=None,
        payload={"msgtype": "m.text", "body": "unrelated"},
    )
    session = _AdapterSession(batch)
    bot = _agent_bot(tmp_path)
    pass_done = asyncio.Event()
    idle = asyncio.Event()

    async def send(delivery: MatrixDelivery) -> str:
        if delivery.delivery_id == "$unrelated":
            message = "unrelated room is unavailable"
            raise OSError(message)
        return "$edit-event"

    async def observe(_delivery: MatrixDelivery, _event_id: str) -> tuple[ProjectedEvent, ...]:
        return (projection("$edit-event", sender=ACCOUNT_ID, ts=2_500, content=edit),)

    worker = MatrixDeliveryWorker(store=principal, send=send, observe_delivered=observe)

    async def recover() -> bool:
        outcome = await worker.recover()
        pass_done.set()
        return outcome.complete

    async def wait_for_work() -> None:
        idle.set()
        await asyncio.Event().wait()

    with patch.object(bot, "_recover_unacknowledged_matrix_deliveries", AsyncMock(side_effect=recover)):
        pumping = asyncio.create_task(
            run_ingestion_pump(
                session,
                principal,
                account_id=ACCOUNT_ID,
                wait_for_work=wait_for_work,
                wake_semantic_dispatch=lambda: None,
                wait_for_delivery_projection=bot._wait_for_delivery_projection,
            ),
        )
        try:
            await asyncio.wait_for(pass_done.wait(), timeout=2)
            await asyncio.wait_for(idle.wait(), timeout=2)
            assert session.acked == [batch]
            assert bot._delivery_recovery_task is not None
            assert not bot._delivery_recovery_task.done()
            assert not bot._delivery_recovery_wake.is_set()
            selections = await _interactive_selection_rows(store)
            assert [row["revision_event_id"] for row in selections] == ["$edit-event"]
        finally:
            pumping.cancel()
            with suppress(asyncio.CancelledError):
                await pumping
            bot._runtime_view.begin_draining()
            bot._delivery_recovery_wake.set()
            if bot._delivery_recovery_task is not None:
                await asyncio.wait_for(bot._delivery_recovery_task, timeout=2)


@pytest.mark.asyncio
async def test_bot_projection_wait_during_shutdown_retains_owner_until_caller_cancels(tmp_path: Path) -> None:
    bot = _agent_bot(tmp_path)
    bot._runtime_view.begin_draining()
    waiting = asyncio.create_task(bot._wait_for_delivery_projection())
    try:
        await asyncio.sleep(0)
        assert not waiting.done()
        assert bot._delivery_recovery_task is None
    finally:
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting


@pytest.mark.asyncio
async def test_projection_wait_consumes_prior_pass_without_resetting_active_backoff(tmp_path: Path) -> None:
    bot = _agent_bot(tmp_path)
    pass_done = asyncio.Event()

    async def recover() -> bool:
        pass_done.set()
        return False

    with patch.object(bot, "_recover_unacknowledged_matrix_deliveries", AsyncMock(side_effect=recover)) as recovery:
        bot._schedule_delivery_recovery()
        await asyncio.wait_for(pass_done.wait(), timeout=2)
        assert await bot._wait_for_delivery_projection() is False
        assert recovery.await_count == 1
        assert not bot._delivery_recovery_wake.is_set()
        waiting = asyncio.create_task(bot._wait_for_delivery_projection())
        try:
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not waiting.done()
            assert recovery.await_count == 1
            assert not bot._delivery_recovery_wake.is_set()
        finally:
            waiting.cancel()
            with suppress(asyncio.CancelledError):
                await waiting
            bot._runtime_view.begin_draining()
            bot._delivery_recovery_wake.set()
            if bot._delivery_recovery_task is not None:
                await asyncio.wait_for(bot._delivery_recovery_task, timeout=2)


@pytest.mark.asyncio
async def test_bot_projection_wait_consumes_last_recovery_wake_during_shutdown(tmp_path: Path) -> None:
    bot = _agent_bot(tmp_path)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def recover() -> bool:
        entered.set()
        await release.wait()
        return True

    with patch.object(bot, "_recover_unacknowledged_matrix_deliveries", AsyncMock(side_effect=recover)):
        waiting = asyncio.create_task(bot._wait_for_delivery_projection())
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            bot._runtime_view.begin_draining()
            recovery_task = bot._delivery_recovery_task
            assert recovery_task is not None
            recovery_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await recovery_task
            assert await asyncio.wait_for(waiting, timeout=1) is False
            assert bot._delivery_recovery_task is None
        finally:
            release.set()
            waiting.cancel()
            with suppress(asyncio.CancelledError):
                await waiting
