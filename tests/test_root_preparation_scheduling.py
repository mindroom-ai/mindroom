"""Independent root preparation remains bounded and owned by coalescing."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

import nio
import pytest

from mindroom.coalescing.batch import CoalescingKey, PreparedTurn, RequesterCoalescingOwner
from mindroom.coalescing.cleanup import ReadyPendingEvent
from mindroom.coalescing.gate import _MAX_ROOT_PREPARATIONS, CoalescingGate
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND
from tests.support.turn_inputs import live_turn_claim, make_pending_event, turn_claim_is_live
from tests.test_turns_focused import _build_harness, _image_event, _room_with_members, _single_agent_config, _text_event

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.conversation_resolver import MessageContext
    from mindroom.dispatch_handoff import DispatchEvent, DispatchPayloadMetadata
    from mindroom.matrix.media import MatrixMediaEvent
    from mindroom.turn_store import TurnClaim


_KEY = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))


async def _admit_root(
    gate: CoalescingGate,
    event_id: str,
    *,
    key: CoalescingKey = _KEY,
    claim: TurnClaim | None = None,
    body: str | None = None,
    silent: bool = False,
) -> None:
    event = nio.RoomMessageText.from_dict(
        {
            "type": "m.room.message",
            "event_id": event_id,
            "sender": "@user:localhost",
            "origin_server_ts": 1_000_000,
            "content": {"msgtype": "m.text", "body": body or event_id},
        },
    )
    source_kind = SILENT_SCHEDULE_SOURCE_KIND if silent else MESSAGE_SOURCE_KIND
    pending = make_pending_event(event, nio.MatrixRoom(key.room_id, "@mindroom:localhost"), source_kind=source_kind)
    if silent:
        pending.facts = replace(pending.facts, silent=True)
    pending.claim = claim
    await gate.admit(
        key,
        source_event_id=event_id,
        ready_result=ReadyPendingEvent(pending_event=pending),
    )


@pytest.mark.asyncio
async def test_independent_root_starts_while_same_key_preparation_is_blocked() -> None:
    """One root's preparation must not serialize unrelated roots from its sender."""
    started = {event_id: asyncio.Event() for event_id in ("$a", "$b")}
    release = asyncio.Event()
    turns: list[PreparedTurn] = []

    async def dispatch(turn: PreparedTurn) -> None:
        turns.append(turn)
        started[turn.event.event_id].set()
        await release.wait()

    gate = CoalescingGate(dispatch_turn=dispatch, debounce_seconds=lambda: 0.0, is_shutting_down=lambda: False)
    try:
        await _admit_root(gate, "$a")
        await asyncio.wait_for(started["$a"].wait(), timeout=1)
        await _admit_root(gate, "$b")
        await asyncio.wait_for(started["$b"].wait(), timeout=1)
        assert gate.has_pending_source_event("$a")
        assert gate.has_pending_source_event("$b")
        assert [turn.coalescing_key for turn in turns] == [_KEY, _KEY]
    finally:
        release.set()
        await gate.drain_all()

    assert not gate.has_pending_source_event("$a")
    assert not gate.has_pending_source_event("$b")


@pytest.mark.asyncio
@pytest.mark.parametrize("separate_rooms", [False, True])
async def test_ninth_root_waits_for_one_of_eight_active_preparations(separate_rooms: bool) -> None:
    """Root fan-out bounds active preparation without losing queued ownership."""
    started = [asyncio.Event() for _ in range(9)]
    release = [asyncio.Event() for _ in range(9)]
    active: set[int] = set()
    peak = 0

    async def dispatch(turn: PreparedTurn) -> None:
        nonlocal peak
        index = int(turn.event.event_id[1:])
        active.add(index)
        peak = max(peak, len(active))
        started[index].set()
        try:
            await release[index].wait()
        finally:
            active.remove(index)

    gate = CoalescingGate(dispatch_turn=dispatch, debounce_seconds=lambda: 0.0, is_shutting_down=lambda: False)
    try:
        for index in range(9):
            key = CoalescingKey(f"!room{index}:localhost", None, _KEY.owner) if separate_rooms else _KEY
            await _admit_root(gate, f"${index}", key=key)
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started[:8])), timeout=1)
        assert not started[8].is_set()
        assert all(gate.has_pending_source_event(f"${index}") for index in range(9))
        release[3].set()
        await asyncio.wait_for(started[8].wait(), timeout=1)
        assert peak == 8
    finally:
        for event in release:
            event.set()
        await gate.drain_all()
    assert not active
    assert not any(gate.has_pending_source_event(f"${index}") for index in range(9))


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [None, "/goal wait for release"], ids=["normal", "bypass"])
async def test_drain_waits_for_detached_root_preparation(body: str | None) -> None:
    """Shutdown cannot report completion while a detached root owns its source."""
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def dispatch(_turn: PreparedTurn) -> None:
        started.set()
        await release.wait()
        finished.set()

    gate = CoalescingGate(dispatch_turn=dispatch, debounce_seconds=lambda: 0.0, is_shutting_down=lambda: False)
    await _admit_root(gate, "$a", body=body)
    await asyncio.wait_for(started.wait(), timeout=1)
    drain = asyncio.create_task(gate.drain_all())
    try:
        await asyncio.sleep(0)
        assert not drain.done()
        assert gate.has_pending_source_event("$a")
    finally:
        release.set()
        result = await asyncio.wait_for(drain, timeout=1)
    assert result.completed
    assert finished.is_set()
    assert not gate.has_pending_source_event("$a")


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting_body", [None, "/goal wait for capacity"], ids=["normal", "bypass"])
async def test_drain_started_before_root_dispatch_registration_waits_for_child(waiting_body: str | None) -> None:
    """A queue drain may create children after shutdown took its first task snapshot.

    Every root preparation slot is taken, so the next root registers only once one of them ends, after the drain began.
    """
    roots = [f"$root{index}" for index in range(_MAX_ROOT_PREPARATIONS + 1)]
    started = {event_id: asyncio.Event() for event_id in roots}
    released = {event_id: asyncio.Event() for event_id in roots}

    async def dispatch(turn: PreparedTurn) -> None:
        started[turn.event.event_id].set()
        await released[turn.event.event_id].wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    for index, event_id in enumerate(roots):
        await _admit_root(
            gate,
            event_id,
            key=CoalescingKey("!room:localhost", None, RequesterCoalescingOwner(f"@user{index}:localhost")),
            body=waiting_body if event_id == roots[-1] else None,
        )
    *preparing, waiting = roots
    await asyncio.wait_for(asyncio.gather(*(started[event_id].wait() for event_id in preparing)), timeout=1)
    assert not started[waiting].is_set()
    drain = asyncio.create_task(gate.drain_all())
    try:
        await asyncio.sleep(0)
        released[preparing[0]].set()
        await asyncio.wait_for(started[waiting].wait(), timeout=1)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(drain), timeout=0.02)
        assert gate.has_pending_source_event(waiting)
    finally:
        for release in released.values():
            release.set()
        result = await asyncio.wait_for(drain, timeout=1)
    assert result.completed


@pytest.mark.asyncio
async def test_bounded_drain_cancels_detached_roots_and_closes_their_events() -> None:
    """Every detached owner participates in the shared shutdown budget."""
    started = [asyncio.Event(), asyncio.Event()]
    release = asyncio.Event()
    cancelled: list[str] = []
    claims = {event_id: live_turn_claim(event_id) for event_id in ("$0", "$1")}

    async def dispatch(turn: PreparedTurn) -> None:
        started[int(turn.event.event_id[1:])].set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.append(turn.event.event_id)
            raise

    gate = CoalescingGate(dispatch_turn=dispatch, debounce_seconds=lambda: 0.0, is_shutting_down=lambda: False)
    try:
        await _admit_root(gate, "$0", claim=claims["$0"])
        await _admit_root(gate, "$1", claim=claims["$1"], body="/goal run next to a normal root")
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started)), timeout=1)
        result = await asyncio.wait_for(gate.drain_all(ready_timeout_seconds=0.01), timeout=1)
        assert not result.completed
        assert result.dispatch_cancelled_count == 2
        assert sorted(cancelled) == ["$0", "$1"]
        assert not any(map(turn_claim_is_live, claims.values()))
    finally:
        release.set()
        await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(("thread_id", "single_conversation"), [("$thread", False), (None, True), (None, False)])
async def test_bypass_is_a_dispatch_barrier_only_within_a_single_conversation(
    thread_id: str | None,
    single_conversation: bool,
) -> None:
    """Room roots can prepare independently on both sides of a BYPASS event; shared conversations stay FIFO."""
    key = CoalescingKey(_KEY.room_id, thread_id, _KEY.owner)
    started: list[str] = []
    first_started, bypass_started, last_started = (asyncio.Event() for _ in range(3))
    release_first, release_bypass = asyncio.Event(), asyncio.Event()

    async def dispatch(turn: PreparedTurn) -> None:
        started.append(turn.event.event_id)
        if turn.event.event_id == "$a":
            first_started.set()
            await release_first.wait()
        elif turn.event.event_id == "$bypass":
            bypass_started.set()
            await release_bypass.wait()
        else:
            last_started.set()

    gate = CoalescingGate(
        dispatch_turn=dispatch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        room_scope_is_single_conversation=lambda _room: single_conversation,
    )
    try:
        await _admit_root(gate, "$a", key=key)
        await asyncio.wait_for(first_started.wait(), timeout=1)
        await _admit_root(gate, "$bypass", key=key, body="/goal start an independent turn")
        await _admit_root(gate, "$c", key=key)
        if thread_id is not None or single_conversation:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(bypass_started.wait(), timeout=0.02)
            assert not last_started.is_set()
            release_first.set()
            await asyncio.wait_for(bypass_started.wait(), timeout=1)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(last_started.wait(), timeout=0.02)
        else:
            await asyncio.wait_for(bypass_started.wait(), timeout=1)
            await asyncio.wait_for(last_started.wait(), timeout=1)
            assert gate.has_pending_source_event("$a")
            assert gate.has_pending_source_event("$bypass")
    finally:
        release_first.set()
        release_bypass.set()
        await gate.drain_all()
    assert started == ["$a", "$bypass", "$c"]


@pytest.mark.asyncio
async def test_room_level_silent_wakes_keep_fifo_order_in_a_threaded_room() -> None:
    """Silent wakes without a thread share the room timeline, even when other BYPASS roots are independent."""
    first_started, second_started, release_first = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def dispatch(turn: PreparedTurn) -> None:
        if turn.event.event_id == "$first":
            first_started.set()
            await release_first.wait()
        else:
            second_started.set()

    gate = CoalescingGate(dispatch_turn=dispatch, debounce_seconds=lambda: 0.0, is_shutting_down=lambda: False)
    try:
        await _admit_root(gate, "$first", silent=True)
        await asyncio.wait_for(first_started.wait(), timeout=1)
        await _admit_root(gate, "$second", silent=True)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(second_started.wait(), timeout=0.02)
        assert gate.has_pending_source_event("$second")
        release_first.set()
        await asyncio.wait_for(second_started.wait(), timeout=1)
    finally:
        release_first.set()
        await gate.drain_all()


@pytest.mark.asyncio
async def test_expired_shutdown_budget_closes_waiting_root_events() -> None:
    """Shutdown closes a root waiting for preparation capacity as well as active roots."""
    started: list[str] = []
    claims = {f"${index}": live_turn_claim(f"${index}") for index in range(9)}
    capacity_full = asyncio.Event()
    release = asyncio.Event()

    async def dispatch(turn: PreparedTurn) -> None:
        started.append(turn.event.event_id)
        if len(started) == 8:
            capacity_full.set()
        await release.wait()

    gate = CoalescingGate(dispatch_turn=dispatch, debounce_seconds=lambda: 0.0, is_shutting_down=lambda: False)
    try:
        for event_id, claim in claims.items():
            await _admit_root(gate, event_id, claim=claim)
        await asyncio.wait_for(capacity_full.wait(), timeout=1)
        async with asyncio.timeout(1):
            result = await gate.drain_all(ready_timeout_seconds=0)
        assert not result.completed
        assert "$8" not in started
        assert not any(map(turn_claim_is_live, claims.values()))
        assert not gate.has_pending_source_event("$8")
    finally:
        release.set()
        await gate.drain_all()


@pytest.mark.asyncio
async def test_failed_root_releases_ownership_and_requests_retry_once() -> None:
    """Detached dispatch errors retain the existing retry and cleanup contract."""
    claim = live_turn_claim("$a")
    retry_sources: list[tuple[str, ...]] = []

    async def dispatch(_turn: PreparedTurn) -> None:
        message = "preparation failed"
        raise RuntimeError(message)

    gate = CoalescingGate(
        dispatch_turn=dispatch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        on_dispatch_failure=lambda _room_id, source_event_ids: retry_sources.append(source_event_ids),
    )
    await _admit_root(gate, "$a", claim=claim)
    result = await gate.drain_all()
    assert not result.completed
    assert result.dispatch_failure_count == 1
    assert retry_sources == [("$a",)]
    assert not turn_claim_is_live(claim)
    assert not gate.has_pending_source_event("$a")


@pytest.mark.asyncio
@pytest.mark.parametrize("bypass", [False, True])
async def test_caption_joins_room_media_while_an_earlier_root_prepares(*, bypass: bool) -> None:
    """Independent preparation does not split a later attachment from its caption."""
    first_started = asyncio.Event()
    media_started = asyncio.Event()
    release = asyncio.Event()
    batches: list[PreparedTurn] = []

    async def dispatch(turn: PreparedTurn) -> None:
        batches.append(turn)
        if turn.event.event_id == "$a":
            first_started.set()
            await release.wait()
        elif "$caption" in turn.handled_turn.source_event_ids:
            media_started.set()

    gate = CoalescingGate(dispatch_turn=dispatch, debounce_seconds=lambda: 60.0, is_shutting_down=lambda: False)

    async def admit_image(event_id: str) -> None:
        pending = make_pending_event(
            _image_event(event_id=event_id),
            nio.MatrixRoom(_KEY.room_id, "@mindroom:localhost"),
            source_kind="image",
        )
        await gate.admit(
            _KEY,
            source_event_id=event_id,
            ready_result=ReadyPendingEvent(pending_event=pending),
        )

    try:
        await _admit_root(gate, "$a")
        await asyncio.wait_for(first_started.wait(), timeout=1)
        expected = [("$a",)]
        if bypass:
            await admit_image("$uncaptioned")
            await _admit_root(gate, "$bypass", body="/goal keep images on each side separate")
            expected.extend([("$uncaptioned",), ("$bypass",)])
        await admit_image("$image")
        await _admit_root(gate, "$caption")
        await asyncio.wait_for(media_started.wait(), timeout=1)
        assert [batch.handled_turn.source_event_ids for batch in batches] == [*expected, ("$image", "$caption")]
        assert [event.event_id for event in batches[-1].media_events] == ["$image"]
    finally:
        release.set()
        await gate.drain_all()


@pytest.mark.asyncio
async def test_controller_prepares_independent_roots_without_changing_reply_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real controller preparation can overlap while each response keeps its own root."""
    config = _single_agent_config(tmp_path, "thread")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    started = {event_id: asyncio.Event() for event_id in ("$a", "$b")}
    release = asyncio.Event()
    resolver = harness.ingress.deps.resolver
    original_extract = resolver.extract_dispatch_context

    async def extract(
        room: nio.MatrixRoom,
        event: DispatchEvent | MatrixMediaEvent,
        *,
        thread_id: str | None,
        payload_metadata: DispatchPayloadMetadata | None = None,
        requester_id: str | None = None,
    ) -> MessageContext:
        started[event.event_id].set()
        if event.event_id == "$a":
            await release.wait()
        return await original_extract(
            room,
            event,
            thread_id=thread_id,
            payload_metadata=payload_metadata,
            requester_id=requester_id,
        )

    monkeypatch.setattr(resolver, "extract_dispatch_context", extract)
    try:
        await harness.ingress.handle_text_event(room, _text_event("@general first", event_id="$a"))
        await asyncio.wait_for(started["$a"].wait(), timeout=1)
        await harness.ingress.handle_text_event(room, _text_event("@general second", event_id="$b"))
        await asyncio.wait_for(started["$b"].wait(), timeout=1)
        assert harness.gate.has_pending_source_event("$a")
    finally:
        release.set()
        await harness.gate.drain_all()
        await harness.runner.settle_inbox_responses()
        await harness.journal_store.close()

    targets = {request.response_envelope.target.resolved_thread_id for request in harness.runner.requests}
    assert targets == {"$a", "$b"}
    for turn in harness.gate_batches:
        assert turn.coalescing_key.thread_id is None
