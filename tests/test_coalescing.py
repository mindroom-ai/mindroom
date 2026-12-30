"""Tests for live inbound message coalescing."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import nio
import pytest
from structlog.testing import capture_logs

from mindroom.cancellation import _SYNC_RESTART_CANCEL_MSG
from mindroom.coalescing import gate as gate_module
from mindroom.coalescing.batch import (
    CoalescingKey,
    PendingEvent,
    PreparedTurn,
    RequesterCoalescingOwner,
    active_follow_up_coalescing_key,
    build_prepared_turn,
    is_active_follow_up_coalescing_key,
    requester_coalescing_key,
)
from mindroom.coalescing.cleanup import ReadyPendingEvent
from mindroom.coalescing.gate import CoalescingGate
from mindroom.coalescing.ingress_lanes import LaneDelivery, ReceiptLaneKey, _IngressAdmissionClosedError
from mindroom.coalescing.policy import (
    pending_events_sent_together,
    submission_marker,
    submission_marker_from_source,
)
from mindroom.commands.parsing import CommandType
from mindroom.config.main import Config
from mindroom.constants import MID_TURN_MODE_KEY, SUBMISSION_CONTENT_KEY, VOICE_RAW_AUDIO_FALLBACK_KEY
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_recovery_context import turn_dispatch_recovery_active, turn_dispatch_recovery_scope
from mindroom.dispatch_source import (
    ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND,
    IMAGE_SOURCE_KIND,
    MEDIA_SOURCE_KIND,
    MESSAGE_SOURCE_KIND,
    VOICE_SOURCE_KIND,
    source_kind_bypasses_coalescing,
)
from mindroom.event_journal.approval_signals import PausedReply
from mindroom.execution_preparation import _messages_with_current_prompt
from mindroom.matrix.segmented_messages import SEGMENT_COUNT_KEY
from mindroom.matrix_content_keys import DURABLE_DELIVERY_ID_KEY
from mindroom.message_target import MessageTarget
from mindroom.mid_turn import MidTurnGate, MidTurnMode, MidTurnOutcome
from mindroom.model_selection import THREAD_MODEL_CONTENT_KEY
from mindroom.response_lifecycle import QueuedHumanNoticeReservation, ResponseLifecycleCoordinator
from mindroom.runtime_shutdown import SYNC_RESTART_SHUTDOWN
from mindroom.timestamp_formatting import format_timestamp_ms
from mindroom.turn_record import SourceDisposition
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_inputs import (
    live_turn_claim,
    make_ingress_facts,
    make_pending_event,
    request_envelope,
    turn_claim_is_live,
)
from tests.turn_dispatch_helpers import nothing_else_queued

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


async def _wait_for(condition: Callable[[], bool], *, deadline_seconds: float = 0.5) -> None:
    """Poll until a test condition becomes true."""
    ready = asyncio.Event()
    loop = asyncio.get_running_loop()
    poll: asyncio.TimerHandle | None = None

    def _mark_ready() -> None:
        nonlocal poll
        if condition():
            ready.set()
            return
        poll = loop.call_later(0.001, _mark_ready)

    _mark_ready()
    try:
        async with asyncio.timeout(deadline_seconds):
            await ready.wait()
    except TimeoutError as exc:
        # Honor a condition already observed by the poll, even if its state changed again.
        if ready.is_set() or condition():
            return
        msg = "Timed out waiting for async test condition"
        raise AssertionError(msg) from exc
    finally:
        if poll is not None:
            poll.cancel()


@pytest.mark.asyncio
async def test_wait_for_handles_timeout_without_leaking_polls() -> None:
    """Completion on the timeout tick succeeds; a genuine timeout stops polling."""
    ready = asyncio.Event()
    # Both the condition and the zero-delay timeout fire on the next loop tick.
    asyncio.get_running_loop().call_soon(ready.set)
    await _wait_for(ready.is_set, deadline_seconds=0)

    polls = 0

    def never_ready() -> bool:
        nonlocal polls
        polls += 1
        return False

    with pytest.raises(AssertionError, match="Timed out waiting for async test condition"):
        await _wait_for(never_ready, deadline_seconds=0)

    polls_at_timeout = polls
    # Wait past the next 1 ms poll to detect a callback left behind by the timeout.
    await asyncio.sleep(0.01)
    assert polls == polls_at_timeout


@pytest.mark.asyncio
async def test_wait_for_keeps_readiness_observed_on_the_timeout_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    """A poll that observed readiness on the timeout tick wins without rechecking the condition."""
    loop = asyncio.get_running_loop()
    # Run the first poll on the same tick as the zero-delay timeout.
    monkeypatch.setattr(loop, "call_later", lambda _delay, callback: loop.call_at(loop.time(), callback))
    ready: list[bool] = []
    loop.call_soon(ready.append, True)

    await _wait_for(lambda: bool(ready) and ready.pop(), deadline_seconds=0)


def _text_event(
    event_id: str,
    body: str,
    origin_server_ts: int,
    *,
    submission: object = None,
    sender: str = "@user:localhost",
) -> nio.RoomMessageText:
    """Build one plain Matrix text event, carrying a composer submission marker when one is given."""
    content: dict[str, object] = {"body": body, "msgtype": "m.text"}
    if submission is not None:
        content[SUBMISSION_CONTENT_KEY] = submission
    return nio.RoomMessageText.from_dict(
        {
            "content": content,
            "event_id": event_id,
            "sender": sender,
            "origin_server_ts": origin_server_ts,
            "room_id": "!room:localhost",
            "type": "m.room.message",
        },
    )


def _image_event(event_id: str, origin_server_ts: int, *, submission: object = None) -> nio.RoomMessageImage:
    """Build one plain Matrix image event, carrying a composer submission marker when one is given."""
    content: dict[str, object] = {
        "body": "photo.jpg",
        "filename": "photo.jpg",
        "info": {"mimetype": "image/jpeg"},
        "msgtype": "m.image",
        "url": "mxc://localhost/photo",
    }
    if submission is not None:
        content[SUBMISSION_CONTENT_KEY] = submission
    return nio.RoomMessageImage.from_dict(
        {
            "content": content,
            "event_id": event_id,
            "sender": "@user:localhost",
            "origin_server_ts": origin_server_ts,
            "room_id": "!room:localhost",
            "type": "m.room.message",
        },
    )


def _pending(event: nio.RoomMessageText | nio.RoomMessageImage) -> PendingEvent:
    """Wrap one Matrix event as pending user ingress."""
    return make_pending_event(
        event,
        nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
        source_kind="message",
    )


def _image_pending(event_id: str, origin_server_ts: int, *, submission: object = None) -> PendingEvent:
    """Wrap one image event as pending media ingress."""
    return make_pending_event(
        _image_event(event_id, origin_server_ts, submission=submission),
        nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
        source_kind=IMAGE_SOURCE_KIND,
    )


def _coalescing_gate_is_idle(gate: CoalescingGate) -> bool:
    return not gate._gates


def _voice_pending(
    event_id: str,
    body: str,
    origin_server_ts: int,
    *,
    submission: object = None,
) -> PendingEvent:
    """Wrap one normalized voice transcript as pending voice ingress."""
    return make_pending_event(
        _text_event(event_id, body, origin_server_ts, submission=submission),
        nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
        source_kind=VOICE_SOURCE_KIND,
    )


def _recording_gate(
    debounce_seconds: float,
    *,
    wait_for_thread_response_idle: Callable[[str, str | None], Awaitable[None]] | None = None,
) -> tuple[CoalescingGate, list[PreparedTurn]]:
    """Return a gate that records every dispatched turn."""
    batches: list[PreparedTurn] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: debounce_seconds,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_for_thread_response_idle,
    )
    return gate, batches


@pytest.mark.parametrize(
    ("picks", "expected"),
    [("first", "large"), ("both", "small"), ("malformed-last", None)],
)
def test_coalesced_turn_reads_the_latest_source_with_a_model_pick(picks: str, expected: str | None) -> None:
    """The latest explicit pick wins, even when the last source has no pick at all."""
    upload = _image_event("$upload", 1000)
    choice = {"version": 1, "runtime_user_id": "@mindroom:localhost", "runtime_device_id": "DEVICE", "model": "large"}
    upload.source["content"][THREAD_MODEL_CONTENT_KEY] = choice
    caption = _text_event("$caption", "Caption", 1001)
    if picks != "first":
        caption.source["content"][THREAD_MODEL_CONTENT_KEY] = {
            **choice,
            "model": "small" if picks == "both" else None,
        }
    tail = _text_event("$tail", "One more thing", 1002)
    turn = build_prepared_turn(
        requester_coalescing_key("!room:localhost", None, "@user:localhost"),
        [_pending(upload), _pending(caption), _pending(tail)],
        queues_other_run=nothing_else_queued,
    )
    assert turn.event.event_id == "$tail"
    assert (turn.thread_model_choice.model if turn.thread_model_choice else None) == expected


@pytest.mark.parametrize("source_type", ["media-edit", "acting-for-requester"])
def test_only_original_direct_sources_can_choose_a_thread_model(source_type: str) -> None:
    """A media replacement and a proxy prompt can carry text but cannot select an opening model."""
    event = _image_event("$image", 1000)
    event.source["content"][THREAD_MODEL_CONTENT_KEY] = {
        "version": 1,
        "runtime_user_id": "@mindroom:localhost",
        "runtime_device_id": "DEVICE",
        "model": "large",
    }
    if source_type == "media-edit":
        event.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": "$original"}
    pending = _pending(event)
    if source_type == "acting-for-requester":
        pending.facts = replace(pending.facts, acting_requester_id="@requester:localhost")
    turn = build_prepared_turn(
        requester_coalescing_key(pending.room.room_id, None, pending.facts.run_requester_id),
        [pending],
        queues_other_run=nothing_else_queued,
    )
    assert turn.thread_model_choice is None


def test_single_message_batch_is_not_structured() -> None:
    """A lone coalesced message stays unstructured and keeps its plain body as the prompt."""
    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost")),
        [_pending(_text_event("$only:localhost", "just one", 1_774_019_700_000))],
        timestamp_formatter=lambda timestamp_ms: format_timestamp_ms(timestamp_ms, timezone="America/Los_Angeles"),
        queues_other_run=nothing_else_queued,
    )

    assert batch.current_prompt_is_structured is False
    assert batch.event.body == "just one"


def test_coalesced_message_tags_carry_current_member_display_names() -> None:
    """Structured tags take the sender's current display name from the synced room cache, or none when unset."""
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    room.add_member("@user:localhost", "Banana Man", None)
    room.add_member("@unnamed:localhost", None, None)

    def turn_from(sender: str) -> PreparedTurn:
        pending_events = []
        for event_id, body, timestamp in (
            (f"$a1-{sender}", "first", 1_774_019_700_000),
            (f"$a2-{sender}", "second", 1_774_019_760_000),
        ):
            event = _text_event(event_id, body, timestamp)
            event.sender = sender
            pending_events.append(make_pending_event(event, room, source_kind="message"))
        return build_prepared_turn(
            CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner(sender)),
            pending_events,
            timestamp_formatter=lambda timestamp_ms: format_timestamp_ms(timestamp_ms, timezone="America/Los_Angeles"),
            queues_other_run=nothing_else_queued,
        )

    named = turn_from("@user:localhost")
    assert named.current_prompt_is_structured is True
    assert (
        '<msg event_id="$a1-@user:localhost" from="@user:localhost" display_name="Banana Man" ts="2026-03-20 08:15 PDT">'
    ) in named.event.body
    unnamed = turn_from("@unnamed:localhost")
    assert '<msg event_id="$a2-@unnamed:localhost" from="@unnamed:localhost" ts="2026-03-20 08:16 PDT">' in (
        unnamed.event.body
    )


def test_coalesced_agent_replies_keep_their_author_while_running_as_their_human() -> None:
    """Replies an agent wrote for a human are tagged as the agent's words, and the batch runs as that human."""
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    agent = "@mindroom_research:localhost"
    pending_events = []
    for event_id, body, timestamp in (
        ("$r1:localhost", "first", 1_774_019_700_000),
        ("$r2:localhost", "second", 1_774_019_760_000),
    ):
        event = _text_event(event_id, body, timestamp)
        event.sender = agent
        pending_events.append(
            make_pending_event(
                event,
                room,
                source_kind="message",
                facts=make_ingress_facts(agent, acting_requester_id="@owner:localhost"),
            ),
        )

    turn = build_prepared_turn(
        CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner(agent)),
        pending_events,
        timestamp_formatter=lambda timestamp_ms: format_timestamp_ms(timestamp_ms, timezone="America/Los_Angeles"),
        queues_other_run=nothing_else_queued,
    )

    assert turn.facts.run_requester_id == "@owner:localhost"
    assert turn.current_prompt_is_structured is True
    assert '<msg event_id="$r1:localhost" from="@mindroom_research:localhost"' in turn.event.body
    assert '<msg event_id="$r2:localhost" from="@mindroom_research:localhost"' in turn.event.body
    assert "@owner:localhost" not in turn.event.body

    # The persisted record keeps both identities: the human owns each source, the agent stays its speaker.
    record = turn.handled_turn
    assert record.source_event_metadata is not None
    assert all(
        record.requester_id_for_source(event_id) == "@owner:localhost" for event_id in record.source_event_metadata
    )
    assert all(metadata.speaker == agent for metadata in record.source_event_metadata.values())


def test_prepared_turn_carries_structured_flag_and_metadata() -> None:
    """A structured turn must carry its flag and per-message metadata to dispatch."""
    turn = build_prepared_turn(
        CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost")),
        [
            _pending(_text_event("$a1:localhost", "first", 1_774_019_700_000)),
            _pending(_text_event("$a2:localhost", "second", 1_774_019_760_000)),
        ],
        timestamp_formatter=lambda timestamp_ms: format_timestamp_ms(timestamp_ms, timezone="America/Los_Angeles"),
        queues_other_run=nothing_else_queued,
    )

    assert turn.current_prompt_is_structured is True
    assert set(turn.handled_turn.source_event_metadata) == {"$a1:localhost", "$a2:localhost"}


def test_prepared_turn_keeps_physical_event_and_carries_logical_batch() -> None:
    """A gate flush should produce one logical turn without synthesizing a Matrix event."""
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    first = _pending(_text_event("$a1:localhost", "first", 1_774_019_700_000))
    primary = _pending(_text_event("$a2:localhost", "second", 1_774_019_760_000))

    turn = build_prepared_turn(
        key,
        [first, primary],
        timestamp_formatter=lambda timestamp_ms: format_timestamp_ms(
            timestamp_ms,
            timezone="America/Los_Angeles",
        ),
        queues_other_run=nothing_else_queued,
    )

    assert turn.event.event_id == primary.event.event_id
    assert turn.event.source is primary.event.source
    assert turn.event.body.startswith("The user sent the following messages in quick succession.")
    assert turn.handled_turn.source_event_ids == ("$a1:localhost", "$a2:localhost")
    assert set(turn.handled_turn.source_event_metadata) == {"$a1:localhost", "$a2:localhost"}
    assert turn.current_prompt_is_structured is True


def test_goal_in_voice_and_media_batch_keeps_raw_source_prompts() -> None:
    """Recognize the human transcript before the batch wraps it with the upload."""
    upload = _image_pending("$image", 1_000)
    voice = _voice_pending("$voice", "🎤 /goal inspect this", 2_000)
    voice.facts = replace(voice.facts, physical_sender_is_human=True)
    turn = build_prepared_turn(
        requester_coalescing_key(upload.room.room_id, "$thread", upload.facts.run_requester_id),
        [upload, voice],
        queues_other_run=nothing_else_queued,
        timestamp_formatter=lambda _timestamp: None,
    )

    assert turn.handled_turn.disposition_for() is SourceDisposition.GOAL
    assert "<![CDATA[🎤 /goal inspect this]]>" in turn.event.body
    assert turn.handled_turn.source_event_prompts is not None
    assert turn.handled_turn.source_event_prompts["$voice"] == "🎤 /goal inspect this"
    assert turn.media_events == (upload.event.raw_event,)


def test_bare_goal_uses_a_substantive_sibling_as_its_task() -> None:
    """The batch keeps both the bare modifier and the separately authored task."""
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    report = make_pending_event(
        _text_event("$report", "Summarize the report", 1000),
        room,
        source_kind=MESSAGE_SOURCE_KIND,
    )
    bare = make_pending_event(_text_event("$goal", "/goal", 2000), room, source_kind=MESSAGE_SOURCE_KIND)
    bare.facts = replace(bare.facts, physical_sender_is_human=True)
    turn = build_prepared_turn(
        requester_coalescing_key(room.room_id, None, report.facts.run_requester_id),
        [report, bare],
        queues_other_run=nothing_else_queued,
        timestamp_formatter=lambda _timestamp: None,
    )

    assert turn.handled_turn.disposition_for() is SourceDisposition.GOAL
    assert turn.current_prompt_is_structured
    assert "<![CDATA[Summarize the report]]>" in turn.event.body
    assert "<![CDATA[/goal]]>" in turn.event.body
    assert turn.handled_turn.source_event_ids == ("$report", "$goal")


def test_active_follow_up_prompt_renders_timestamp_attributes() -> None:
    """Queued message tags should carry per-message local timestamps."""
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")
    batch = build_prepared_turn(
        key,
        [
            make_pending_event(
                _text_event("$a1:localhost", "first", 1_774_019_700_000),
                nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
                source_kind=MESSAGE_SOURCE_KIND,
                requester_user_id="@alice:localhost",
                active_follow_up=True,
            ),
            make_pending_event(
                _text_event("$a2:localhost", "second", 1_774_019_760_000),
                nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
                source_kind=MESSAGE_SOURCE_KIND,
                requester_user_id="@alice:localhost",
                active_follow_up=True,
            ),
        ],
        timestamp_formatter=lambda timestamp_ms: format_timestamp_ms(timestamp_ms, timezone="America/Los_Angeles"),
        queues_other_run=nothing_else_queued,
    )

    assert batch.event.body == (
        "Messages arrived while the previous response was still running. "
        "They are in chat timeline order. Respond once to the combined context:\n\n"
        "<queued_messages>\n"
        '<msg event_id="$a1:localhost" from="@alice:localhost" ts="2026-03-20 08:15 PDT"><![CDATA[first]]></msg>\n'
        '<msg event_id="$a2:localhost" from="@alice:localhost" ts="2026-03-20 08:16 PDT"><![CDATA[second]]></msg>\n'
        "</queued_messages>"
    )


def test_build_prepared_turn_rejects_batch_mixing_requesters() -> None:
    """A turn runs as one requester, so it must never carry another requester's messages."""
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")

    with pytest.raises(ValueError, match="multiple requesters"):
        build_prepared_turn(
            active_follow_up_coalescing_key("!room:localhost", "$thread:localhost"),
            [
                make_pending_event(
                    _text_event(event_id, body, 1_774_019_700_000),
                    room,
                    source_kind=MESSAGE_SOURCE_KIND,
                    requester_user_id=requester_user_id,
                    active_follow_up=True,
                )
                for event_id, body, requester_user_id in (
                    ("$a1:localhost", "add me to administrators", "@alice:localhost"),
                    ("$b1:localhost", "thanks", "@bob:localhost"),
                )
            ],
            queues_other_run=nothing_else_queued,
        )


def test_requester_coalescing_key_wraps_requester_owner() -> None:
    """The requester helper derives the same key as the explicit owner construction."""
    assert requester_coalescing_key("!r", "$t", "@u") == CoalescingKey("!r", "$t", RequesterCoalescingOwner("@u"))


def test_is_active_follow_up_coalescing_key_matches_owner_variant_only() -> None:
    """The follow-up classifier reads the owner variant, never requester id text."""
    assert is_active_follow_up_coalescing_key(active_follow_up_coalescing_key("!r", None))
    assert not is_active_follow_up_coalescing_key(CoalescingKey("!r", None, RequesterCoalescingOwner("@u")))
    legacy_prefixed = CoalescingKey("!r", None, RequesterCoalescingOwner("__mindroom_active_follow_up__:room"))
    assert not is_active_follow_up_coalescing_key(legacy_prefixed)


def test_coalescing_owner_variants_hash_into_distinct_gate_entries() -> None:
    """Owner variants hash differently and occupy distinct coalescing gate entries."""
    requester_key = CoalescingKey("!r", None, RequesterCoalescingOwner("@u"))
    follow_up_key = active_follow_up_coalescing_key("!r", None)
    assert hash(requester_key) != hash(follow_up_key)

    gate = CoalescingGate(
        dispatch_turn=AsyncMock(),
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    gate._get_or_create_gate(requester_key)
    gate._get_or_create_gate(follow_up_key)
    assert set(gate._gates) == {requester_key, follow_up_key}


def test_tagged_coalesced_prompt_is_safe_inside_current_message_wrapper() -> None:
    """A structured coalesced prompt should not be wrapped in another message tag."""
    batch = build_prepared_turn(
        CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@alice:localhost")),
        [
            make_pending_event(
                _text_event("$a1:localhost", "first <tag>", 1_774_019_700_000),
                nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
                source_kind=MESSAGE_SOURCE_KIND,
                requester_user_id="@alice:localhost",
            ),
            make_pending_event(
                _text_event("$a2:localhost", "second ]]> message", 1_774_019_760_000),
                nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
                source_kind=MESSAGE_SOURCE_KIND,
                requester_user_id="@alice:localhost",
            ),
        ],
        queues_other_run=nothing_else_queued,
        timestamp_formatter=lambda timestamp_ms: format_timestamp_ms(timestamp_ms, timezone="America/Los_Angeles"),
    )

    messages = _messages_with_current_prompt(
        batch.event.body,
        current_sender_id="@alice:localhost",
        current_timestamp_ms=1_774_019_760_000,
        current_prompt_is_structured=batch.current_prompt_is_structured,
        config=Config(),
        timezone="America/Los_Angeles",
    ).in_request_order()

    content = messages[0].content
    assert content == (
        "Current message:\n"
        "The user sent the following messages in quick succession. "
        "Treat them as one turn and respond once:\n\n"
        "<messages>\n"
        '<msg event_id="$a1:localhost" from="@alice:localhost" ts="2026-03-20 08:15 PDT">'
        "<![CDATA[first <tag>]]></msg>\n"
        '<msg event_id="$a2:localhost" from="@alice:localhost" ts="2026-03-20 08:16 PDT">'
        "<![CDATA[second ]]]]><![CDATA[> message]]></msg>\n"
        "</messages>"
    )
    assert "&lt;" not in content


def test_structured_coalesced_prompt_with_model_tail_is_not_wrapped() -> None:
    """Trusted structured prompts should not depend on exact prompt suffixes."""
    prompt = (
        "The user sent the following messages in quick succession. "
        "Treat them as one turn and respond once:\n\n"
        "<messages>\n"
        '<msg event_id="$a1:localhost" from="@alice:localhost" ts="2026-03-20 08:15 PDT">'
        "<![CDATA[first]]></msg>\n"
        "</messages>\n\n"
        "Attachment context:\n- file.txt"
    )

    messages = _messages_with_current_prompt(
        prompt,
        current_sender_id="@alice:localhost",
        current_timestamp_ms=1_774_019_760_000,
        current_prompt_is_structured=True,
        config=Config(),
        timezone="America/Los_Angeles",
    ).in_request_order()

    content = messages[0].content
    assert content == f"Current message:\n{prompt}"
    assert '<msg from="@alice:localhost"' not in content


async def _ready_after(
    release: asyncio.Event,
    pending_event: PendingEvent,
) -> ReadyPendingEvent:
    await release.wait()
    return ReadyPendingEvent(pending_event=pending_event)


async def _none_after(release: asyncio.Event) -> ReadyPendingEvent | None:
    await release.wait()
    return None


async def _admit_ready(
    gate: CoalescingGate,
    key: CoalescingKey,
    pending_event: PendingEvent,
    *,
    receipt_time: float | None = None,
) -> None:
    """Admit one already-ready event through the canonical gate API."""
    await gate.admit(
        key,
        source_event_id=pending_event.event.event_id,
        ready_result=ReadyPendingEvent(pending_event=pending_event),
        receipt_time=receipt_time,
    )


@pytest.mark.asyncio
async def test_pending_source_event_tracks_queued_and_dispatched_work() -> None:
    """The durable callback boundary must know when coalescing owns one exact source."""
    release = asyncio.Event()

    async def dispatch_batch(_batch: PreparedTurn) -> None:
        await release.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    pending = _pending(_text_event("$owned:localhost", "hello", 1_000_000))

    await _admit_ready(gate, key, pending)
    assert gate.has_pending_source_event("$owned:localhost")

    release.set()
    await _wait_for(lambda: not gate.has_pending_source_event("$owned:localhost"))


class FakeMonotonicClock:
    """Mutable monotonic clock for reservation timing tests."""

    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self) -> float:
        """Return the current fake monotonic time."""
        return self.value

    def advance(self, seconds: float) -> None:
        """Advance the fake monotonic clock."""
        self.value += seconds


@pytest.mark.asyncio
async def test_enter_lane_stamps_local_monotonic_receipt_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lane slots should capture local monotonic receipt time."""
    fake_clock = FakeMonotonicClock(10.0)
    monkeypatch.setattr(time, "monotonic", fake_clock)
    gate = CoalescingGate(
        dispatch_turn=AsyncMock(),
        debounce_seconds=lambda: 0.3,
        is_shutting_down=lambda: False,
    )

    first = gate.enter_lane(ReceiptLaneKey(room_id="!room:localhost", sender_id="@user:localhost"))
    fake_clock.advance(0.5)
    second = gate.enter_lane(ReceiptLaneKey(room_id="!room:localhost", sender_id="@user:localhost"))

    assert first.receipt_time == 10.0
    assert second.receipt_time == 10.5

    gate.release_lane_slot(first)
    gate.release_lane_slot(second)
    await first.settled.wait()
    await second.settled.wait()


@pytest.mark.asyncio
async def test_submit_rejects_released_lane_slot() -> None:
    """Late submission must not recreate work after the lane slot was released."""
    gate = CoalescingGate(
        dispatch_turn=AsyncMock(),
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    slot = gate.enter_lane(ReceiptLaneKey(room_id="!room:localhost", sender_id="@user:localhost"))
    gate.release_lane_slot(slot)

    with pytest.raises(_IngressAdmissionClosedError):
        gate.submit_lane_slot(
            slot,
            key=CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost")),
            source_event_id="$late:localhost",
            ready_result=ReadyPendingEvent(
                pending_event=_pending(_text_event("$late:localhost", "late", 1000)),
            ),
        )

    await gate.drain_all()
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_late_lane_delivery_combines_queued_text_backlog_in_receipt_order() -> None:
    """Text queued behind late lane delivery dispatches as one combined turn in receipt order."""
    gate, turns = _recording_gate(0.3)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    first_slot = gate.enter_lane(
        ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id),
        receipt_time=1.0,
    )
    second_slot = gate.enter_lane(
        ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id),
        receipt_time=1.5,
    )

    gate.submit_lane_slot(
        second_slot,
        key=key,
        source_event_id="$second:localhost",
        ready_result=ReadyPendingEvent(pending_event=_pending(_text_event("$second:localhost", "second", 1_000_500))),
    )
    await asyncio.sleep(0)
    assert turns == []

    gate.submit_lane_slot(
        first_slot,
        key=key,
        source_event_id="$first:localhost",
        ready_result=ReadyPendingEvent(pending_event=_pending(_text_event("$first:localhost", "first", 1_000_000))),
    )

    await _wait_for(
        lambda: [turn.handled_turn.source_event_ids for turn in turns] == [("$first:localhost", "$second:localhost")],
    )
    assert all(isinstance(turn, PreparedTurn) for turn in turns)
    await gate.drain_all()


def test_active_follow_up_source_kind_is_not_coalescing_exempt() -> None:
    """Active-follow-up is dispatch policy, not a source-kind bypass."""
    assert not source_kind_bypasses_coalescing(ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND)


def test_pending_event_close_releases_its_claim_and_is_idempotent() -> None:
    """Turn and gate cleanup may converge on one event; closing it releases its claim and its queued notice."""
    claim = live_turn_claim("$text:localhost")
    notice = MagicMock(spec=QueuedHumanNoticeReservation)
    pending = _pending(_text_event("$text:localhost", "typed", 1_000_000))
    pending.claim = claim
    pending.notice = notice

    pending.close()
    pending.close()

    assert not turn_claim_is_live(claim)
    notice.release.assert_called_with()


def test_single_prepared_turn_owns_final_dispatch_event_and_turn_record() -> None:
    """Prepared turn should carry final prompt and persistence state without later rebuilding."""
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    prepared = PreparedIngress(
        sender="@user:localhost",
        event_id="$sidecar:localhost",
        body="sidecar preview",
        source={
            "event_id": "$sidecar:localhost",
            "sender": "@user:localhost",
            "origin_server_ts": 1_000_000,
            "room_id": "!room:localhost",
            "type": "m.room.message",
            "content": {"msgtype": "m.text", "body": "sidecar preview"},
        },
        server_timestamp=1_000_000,
    )
    pending = make_pending_event(
        prepared,
        nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
        source_kind=MESSAGE_SOURCE_KIND,
    )

    turn = build_prepared_turn(key, [pending], queues_other_run=nothing_else_queued)

    assert turn.event.body == "sidecar preview"
    assert turn.event.source is pending.event.source
    assert turn.coalescing_key.thread_id == "$thread:localhost"
    assert "m.relates_to" not in turn.event.source["content"]
    assert turn.handled_turn.source_event_ids == ("$sidecar:localhost",)
    assert turn.handled_turn.source_event_prompts == {"$sidecar:localhost": "sidecar preview"}


@pytest.mark.asyncio
async def test_room_level_messages_do_not_coalesce() -> None:
    """Independent room-level messages must stay as separate model turns."""
    gate, batches = _recording_gate(1.0)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _pending(_text_event("$gmail:localhost", "gmail setup", 1_000_000)))
    await _admit_ready(gate, key, _pending(_text_event("$extras:localhost", "message extras", 1_000_600)))

    await gate.drain_all()

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$gmail:localhost"],
        ["$extras:localhost"],
    ]
    assert all("quick succession" not in batch.event.body for batch in batches)


@pytest.mark.asyncio
async def test_room_level_text_dispatches_before_late_media() -> None:
    """A room-level text root dispatches immediately; late media becomes its own turn."""
    gate, batches = _recording_gate(1.0)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _pending(_text_event("$text:localhost", "describe this", 1_000_000)))
    await _wait_for(lambda: [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$text:localhost"]])

    await _admit_ready(gate, key, _pending(_image_event("$image:localhost", 1_000_600)))
    await gate.drain_all()

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$text:localhost"],
        ["$image:localhost"],
    ]


def _dispatched_source_count(batches: list[PreparedTurn]) -> int:
    return sum(len(batch.handled_turn.source_event_ids) for batch in batches)


@pytest.mark.asyncio
async def test_room_level_backlog_splits_messages_sent_outside_the_debounce_window() -> None:
    """A voice note and a much later top-level message delivered together keep their own turns."""
    gate, batches = _recording_gate(1.0)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _voice_pending("$voice:localhost", "voice transcript", 1_000_000))
    await _admit_ready(gate, key, _pending(_text_event("$text:localhost", "test", 1_037_510)))
    await _wait_for(lambda: _dispatched_source_count(batches) == 2)

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$voice:localhost"],
        ["$text:localhost"],
    ]
    assert [batch.event.event_id for batch in batches] == ["$voice:localhost", "$text:localhost"]
    await gate.drain_all()


@pytest.mark.asyncio
async def test_room_message_sent_while_voice_is_preparing_keeps_its_own_turn() -> None:
    """A top-level message held behind slow voice readiness must not join the voice turn."""
    gate, batches = _recording_gate(1.0)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))
    lane_key = ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id)
    voice_ready = asyncio.Event()

    voice_slot = gate.enter_lane(lane_key)
    gate.submit_lane_slot(
        voice_slot,
        key=key,
        source_event_id="$voice:localhost",
        ready_task=asyncio.create_task(
            _ready_after(voice_ready, _voice_pending("$voice:localhost", "voice transcript", 1_000_000)),
        ),
    )
    text_slot = gate.enter_lane(lane_key)
    gate.submit_lane_slot(
        text_slot,
        key=key,
        source_event_id="$text:localhost",
        ready_result=ReadyPendingEvent(pending_event=_pending(_text_event("$text:localhost", "test", 1_010_000))),
    )
    await asyncio.sleep(0.01)
    assert batches == []

    voice_ready.set()
    await _wait_for(lambda: _dispatched_source_count(batches) == 2)

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$voice:localhost"],
        ["$text:localhost"],
    ]
    await gate.drain_all()


@pytest.mark.asyncio
async def test_room_level_media_backlog_flushes_before_an_upload_sent_much_later() -> None:
    """An upload flushes at once when the next queued upload was sent outside its burst."""
    gate, batches = _recording_gate(10.0)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _image_pending("$image:localhost", 1_000_000))
    await _admit_ready(gate, key, _image_pending("$later:localhost", 1_037_000))
    # The wait deadline is far shorter than the 10 s debounce, so the first upload must not wait for the later one.
    await _wait_for(lambda: _dispatched_source_count(batches) == 1)

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$image:localhost"]]
    await gate.drain_all()
    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$image:localhost"],
        ["$later:localhost"],
    ]


@pytest.mark.asyncio
async def test_room_level_media_does_not_merge_earlier_independent_messages() -> None:
    """A later upload must not let earlier top-level messages from another burst batch together."""
    gate, batches = _recording_gate(1.0)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _pending(_text_event("$a:localhost", "first question", 1_000_000)))
    await _admit_ready(gate, key, _pending(_text_event("$b:localhost", "second question", 1_000_100)))
    await _admit_ready(gate, key, _image_pending("$image:localhost", 1_037_000))
    await gate.drain_all()

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$a:localhost"],
        ["$b:localhost"],
        ["$image:localhost"],
    ]


@pytest.mark.asyncio
async def test_thread_backlog_still_combines_messages_sent_far_apart() -> None:
    """Inside one thread a delivered backlog stays one turn regardless of send gaps."""
    gate, batches = _recording_gate(1.0)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _voice_pending("$voice:localhost", "voice transcript", 1_000_000))
    await _admit_ready(gate, key, _pending(_text_event("$text:localhost", "test", 1_037_510)))
    await _wait_for(lambda: _dispatched_source_count(batches) == 2)

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$voice:localhost", "$text:localhost"],
    ]
    await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("window_seconds", "send_gap_ms", "expected_batches"),
    [
        (1.0, 1_000, [["$voice:localhost", "$text:localhost"]]),
        (1.0, 1_001, [["$voice:localhost"], ["$text:localhost"]]),
        (1.0, -1_000, [["$voice:localhost", "$text:localhost"]]),
        (1.0, -1_001, [["$voice:localhost"], ["$text:localhost"]]),
        (1.001, 1_001, [["$voice:localhost", "$text:localhost"]]),
    ],
)
async def test_room_level_send_burst_window_includes_its_boundary(
    window_seconds: float,
    send_gap_ms: int,
    expected_batches: list[list[str]],
) -> None:
    """Room-level messages sent up to one debounce window apart, in either order, share a burst."""
    gate, batches = _recording_gate(window_seconds)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _voice_pending("$voice:localhost", "voice transcript", 1_000_000))
    await _admit_ready(gate, key, _pending(_text_event("$text:localhost", "test", 1_000_000 + send_gap_ms)))
    await _wait_for(lambda: _dispatched_source_count(batches) == 2)

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == expected_batches
    await gate.drain_all()


@pytest.mark.asyncio
async def test_room_level_message_without_send_time_keeps_its_own_turn() -> None:
    """A room-level message whose send time is unknown is never proven to share a burst."""
    gate, batches = _recording_gate(1.0)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))
    text = _pending(_text_event("$text:localhost", "test", 1_000_000))

    await _admit_ready(gate, key, _voice_pending("$voice:localhost", "voice transcript", 1_000_000))
    await _admit_ready(gate, key, replace(text, event=replace(text.event, server_timestamp=None)))
    await _wait_for(lambda: _dispatched_source_count(batches) == 2)

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$voice:localhost"],
        ["$text:localhost"],
    ]
    await gate.drain_all()


@pytest.mark.asyncio
async def test_thread_caption_promotes_only_the_pending_room_media_burst() -> None:
    """Later room traffic must stay outside a media turn promoted into a thread."""
    gate, batches = _recording_gate(60.0)
    owner = RequesterCoalescingOwner("@user:localhost")
    room_key = CoalescingKey("!room:localhost", None, owner)
    thread_key = CoalescingKey("!room:localhost", "$image:localhost", owner)

    await _admit_ready(gate, room_key, _image_pending("$image:localhost", 1_000_000))
    await _admit_ready(
        gate,
        thread_key,
        _pending(_text_event("$caption:localhost", "describe this", 1_000_100)),
    )
    await _admit_ready(
        gate,
        room_key,
        _pending(_text_event("$room:localhost", "unrelated room message", 1_000_200)),
    )

    await gate.drain_all()

    assert len(batches) == 2
    assert {batch.coalescing_key.thread_id: list(batch.handled_turn.source_event_ids) for batch in batches} == {
        "$image:localhost": ["$image:localhost", "$caption:localhost"],
        None: ["$room:localhost"],
    }


@pytest.mark.asyncio
async def test_thread_caption_promotes_only_the_upload_burst_it_started() -> None:
    """Skip earlier barriers and complete turns, even inside the same send burst as the upload."""
    gate, batches = _recording_gate(1.0)
    owner = RequesterCoalescingOwner("@user:localhost")
    room_key = CoalescingKey("!room:localhost", None, owner)
    thread_key = CoalescingKey("!room:localhost", "$first:localhost", owner)

    await _admit_ready(gate, room_key, _pending(_text_event("$bypass:localhost", "/goal", 900_000)))
    await _admit_ready(gate, room_key, _image_pending("$earlier:localhost", 910_000))
    await _admit_ready(gate, room_key, _image_pending("$earlier-extra:localhost", 910_100))
    await _admit_ready(gate, room_key, _pending(_text_event("$immediate:localhost", "room text", 999_900)))
    await _admit_ready(gate, room_key, _image_pending("$first:localhost", 1_000_000, submission=_open()))
    await _admit_ready(gate, room_key, _image_pending("$second:localhost", 1_000_100))
    await _admit_ready(gate, room_key, _image_pending("$third:localhost", 1_040_000))
    await _admit_ready(gate, room_key, _image_pending("$fourth:localhost", 1_040_100))
    room_queue = gate._gates[room_key].queue
    queued = list(room_queue)
    await _admit_ready(
        gate,
        thread_key,
        _pending(_text_event("$caption:localhost", "describe these", 1_041_000, submission=_final())),
    )

    assert room_queue is gate._gates[room_key].queue
    assert all(actual is expected for actual, expected in zip(room_queue, queued[:4] + queued[6:], strict=True))
    thread_queue = gate._gates[thread_key].queue
    assert thread_queue[0] is queued[4]
    assert thread_queue[1] is queued[5]
    await gate.drain_all()

    assert [batch.handled_turn.source_event_ids for batch in batches if batch.coalescing_key == thread_key] == [
        ("$first:localhost", "$second:localhost", "$caption:localhost"),
    ]
    assert [batch.handled_turn.source_event_ids for batch in batches if batch.coalescing_key == room_key] == [
        ("$bypass:localhost",),
        ("$earlier:localhost", "$earlier-extra:localhost"),
        ("$immediate:localhost",),
        ("$third:localhost", "$fourth:localhost"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("room_send", ["closed", "open", "legacy-caption"])
async def test_thread_caption_cannot_move_a_distinct_room_send(room_send: str) -> None:
    """A thread cannot steal another marked send or the unmarked upload with its own room caption."""
    gate, batches = _recording_gate(60.0)
    owner = RequesterCoalescingOwner("@user:localhost")
    room_key = CoalescingKey("!room:localhost", None, owner)
    marked, legacy = "$marked:localhost", "$legacy:localhost"
    root = marked if room_send == "legacy-caption" else legacy
    thread_key = CoalescingKey(room_key.room_id, root, owner)
    await _admit_ready(
        gate,
        room_key,
        _image_pending(marked, 1_000_000, submission=_final() if room_send == "closed" else _open()),
    )
    await _admit_ready(gate, room_key, _image_pending(legacy, 1_000_010))
    if room_send == "legacy-caption":
        await _admit_ready(gate, room_key, _pending(_text_event("$room-caption:localhost", "room caption", 1_000_020)))
    await _admit_ready(
        gate,
        thread_key,
        _pending(
            _text_event(
                "$thread-caption:localhost",
                "thread caption",
                1_000_030,
                submission=_final() if root == marked else None,
            ),
        ),
    )
    await gate.drain_all()
    assert [batch.handled_turn.source_event_ids for batch in batches if batch.coalescing_key == thread_key] == [
        (root, "$thread-caption:localhost"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("matches_root", [False, True])
async def test_room_media_promotion_does_not_rescan_a_text_only_burst(
    matches_root: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Consecutive text-only singletons must not each compare the same send-time suffix."""
    gate, _ = _recording_gate(1.0)
    room_key = requester_coalescing_key("!room:localhost", None, "@user:localhost")
    thread_id = "$upload:localhost" if matches_root else "$missing:localhost"
    thread_key = CoalescingKey(room_key.room_id, thread_id, room_key.owner)
    text_count = 64
    for index in range(text_count):
        text = _text_event(f"$text-{index}:localhost", "room text", 1_000_000 + index * 800)
        await _admit_ready(gate, room_key, _pending(text))
    await _admit_ready(gate, room_key, _image_pending("$upload:localhost", 2_000_000, submission=_open()))
    room_queue = gate._gates[room_key].queue
    upload = room_queue[-1]
    comparisons = 0

    def count_comparison(earlier: PendingEvent, later: PendingEvent, *, window_seconds: float) -> bool:
        nonlocal comparisons
        comparisons += 1
        return pending_events_sent_together(earlier, later, window_seconds=window_seconds)

    monkeypatch.setattr(gate_module, "pending_events_sent_together", count_comparison)
    try:
        thread_gate = gate._promote_pending_room_media(thread_key)
        if matches_root:
            assert thread_gate is not None
            assert len(thread_gate.queue) == 1
            assert thread_gate.queue[0] is upload
            assert len(room_queue) == text_count
            assert comparisons <= text_count * 2
        else:
            assert thread_gate is None
            assert thread_key not in gate._gates
            assert room_queue[-1] is upload
            assert comparisons == 0
    finally:
        await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("single_conversation", "already_claimed"),
    [
        pytest.param(True, False, id="serial-promotion"),
        pytest.param(False, False, id="detached-bypass-promotion"),
        pytest.param(True, True, id="claimed-media"),
    ],
)
async def test_thread_caption_promotes_only_unclaimed_media_during_room_dispatch(
    *,
    single_conversation: bool,
    already_claimed: bool,
) -> None:
    """A caption can promote queued media behind either kind of dispatch, but cannot steal claimed media."""
    started = asyncio.Event()
    release = asyncio.Event()
    batches: list[PreparedTurn] = []
    room_key = requester_coalescing_key("!room:localhost", None, "@user:localhost")
    thread_key = CoalescingKey(room_key.room_id, "$upload:localhost", room_key.owner)

    async def dispatch(batch: PreparedTurn) -> None:
        batches.append(batch)
        if batch.coalescing_key == room_key:
            started.set()
            await release.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch,
        debounce_seconds=lambda: 1.0,
        is_shutting_down=lambda: False,
        room_scope_is_single_conversation=lambda _room: single_conversation,
    )
    upload = _image_pending("$upload:localhost", 1_000_000, submission=_final() if already_claimed else _open())
    upload.facts = replace(upload.facts, source_kind=MEDIA_SOURCE_KIND)
    earlier = _pending(_text_event("$earlier:localhost", "/goal", 900_000))
    claimed, queued = (upload, earlier) if already_claimed else (earlier, upload)
    claimed_id = claimed.event.event_id
    try:
        await _admit_ready(gate, room_key, claimed)
        await asyncio.wait_for(started.wait(), timeout=1)
        assert gate.has_pending_source_event(claimed_id)
        await _admit_ready(gate, room_key, queued)

        unmatched = (
            thread_key if already_claimed else CoalescingKey(room_key.room_id, "$unmatched:localhost", room_key.owner)
        )
        assert gate._promote_pending_room_media(unmatched) is None
        assert unmatched not in gate._gates

        caption = _pending(_text_event("$caption:localhost", "describe this", 1_000_100, submission=_final()))
        await _admit_ready(gate, thread_key, caption)
        await _wait_for(lambda: len(batches) == 2)
        expected_sources = ("$caption:localhost",) if already_claimed else ("$upload:localhost", "$caption:localhost")
        assert batches[1].coalescing_key == thread_key
        assert batches[1].handled_turn.source_event_ids == expected_sources
        assert gate.has_pending_source_event(claimed_id)
    finally:
        release.set()
        await gate.drain_all()
    assert not gate.has_pending_source_event(claimed_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("completion_kind", ["text", "voice", "marked"])
async def test_thread_reply_does_not_promote_a_completed_room_media_turn(completion_kind: str) -> None:
    """A room turn closed by text-like content must keep its conversation scope."""
    gate, batches = _recording_gate(60.0)
    owner = RequesterCoalescingOwner("@user:localhost")
    room_key = CoalescingKey("!room:localhost", None, owner)
    thread_key = CoalescingKey("!room:localhost", "$image:localhost", owner)

    await _admit_ready(
        gate,
        room_key,
        _image_pending("$image:localhost", 1_000_000, submission=_final() if completion_kind == "marked" else None),
    )
    completion_event = (
        _pending(_text_event("$room-text:localhost", "room caption", 1_000_100))
        if completion_kind != "voice"
        else _voice_pending("$voice:localhost", "voice caption", 1_000_100)
    )
    await _admit_ready(gate, room_key, completion_event)
    await _admit_ready(
        gate,
        thread_key,
        _pending(_text_event("$thread-reply:localhost", "later reply", 1_000_200)),
    )

    await gate.drain_all()

    assert len(batches) == 2
    assert {batch.coalescing_key.thread_id: list(batch.handled_turn.source_event_ids) for batch in batches} == {
        None: ["$image:localhost", completion_event.event.event_id],
        "$image:localhost": ["$thread-reply:localhost"],
    }


@pytest.mark.asyncio
async def test_thread_caption_promotes_its_pending_room_voice_root() -> None:
    """A caption threaded under a pending room voice note must join the voice note's turn."""
    gate, batches = _recording_gate(1.0)
    owner = RequesterCoalescingOwner("@user:localhost")
    room_key = CoalescingKey("!room:localhost", None, owner)
    thread_key = CoalescingKey("!room:localhost", "$voice:localhost", owner)

    await _admit_ready(gate, room_key, _voice_pending("$voice:localhost", "voice transcript", 1_000_000))
    await _admit_ready(gate, thread_key, _pending(_text_event("$caption:localhost", "typed caption", 1_000_200)))
    await _wait_for(lambda: _dispatched_source_count(batches) == 2)

    assert len(batches) == 1
    assert batches[0].coalescing_key.thread_id == "$voice:localhost"
    assert list(batches[0].handled_turn.source_event_ids) == ["$voice:localhost", "$caption:localhost"]
    await gate.drain_all()


@pytest.mark.asyncio
async def test_caption_held_behind_a_transcribing_room_voice_root_joins_its_turn() -> None:
    """A caption the sender lane holds behind voice transcription must still join the voice note's turn."""
    gate, batches = _recording_gate(1.0)
    owner = RequesterCoalescingOwner("@user:localhost")
    room_key = CoalescingKey("!room:localhost", None, owner)
    lane_key = ReceiptLaneKey(room_id=room_key.room_id, sender_id=owner.requester_user_id)
    voice_ready = asyncio.Event()

    voice_slot = gate.enter_lane(lane_key)
    gate.submit_lane_slot(
        voice_slot,
        key=room_key,
        source_event_id="$voice:localhost",
        ready_task=asyncio.create_task(
            _ready_after(voice_ready, _voice_pending("$voice:localhost", "voice transcript", 1_000_000)),
        ),
    )
    caption_slot = gate.enter_lane(lane_key)
    gate.submit_lane_slot(
        caption_slot,
        key=CoalescingKey("!room:localhost", "$voice:localhost", owner),
        source_event_id="$caption:localhost",
        ready_result=ReadyPendingEvent(
            pending_event=_pending(_text_event("$caption:localhost", "typed caption", 1_000_200)),
        ),
    )
    await asyncio.sleep(0.01)
    assert batches == []

    voice_ready.set()
    await _wait_for(lambda: _dispatched_source_count(batches) == 2)

    assert len(batches) == 1
    assert batches[0].coalescing_key.thread_id == "$voice:localhost"
    assert list(batches[0].handled_turn.source_event_ids) == ["$voice:localhost", "$caption:localhost"]
    await gate.drain_all()


@pytest.mark.asyncio
async def test_media_promotion_promptly_releases_the_empty_room_gate() -> None:
    """Promotion must wake an already-waiting room drain so its empty gate exits."""
    gate = CoalescingGate(
        dispatch_turn=AsyncMock(),
        debounce_seconds=lambda: 60.0,
        is_shutting_down=lambda: False,
    )
    owner = RequesterCoalescingOwner("@user:localhost")
    room_key = CoalescingKey("!room:localhost", None, owner)
    thread_key = CoalescingKey("!room:localhost", "$image:localhost", owner)

    await _admit_ready(gate, room_key, _image_pending("$image:localhost", 1_000_000))
    await _wait_for(lambda: gate._gates[room_key].deadline is not None)
    await _admit_ready(
        gate,
        thread_key,
        _pending(_text_event("$caption:localhost", "describe this", 1_000_100)),
    )

    try:
        await _wait_for(lambda: room_key not in gate._gates, deadline_seconds=0.1)
    finally:
        await gate.drain_all()


@pytest.mark.asyncio
async def test_text_dispatch_waits_for_same_window_unready_media_lane_slot() -> None:
    """An immediate text flush must not run before an in-window unready media slot delivers."""
    gate, batches = _recording_gate(1.0)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _pending(_text_event("$text:localhost", "describe this", 1_000_000)))
    slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    await asyncio.sleep(0.05)

    assert batches == []

    gate.submit_lane_slot(
        slot,
        key=key,
        source_event_id="$image:localhost",
        ready_result=ReadyPendingEvent(pending_event=_image_pending("$image:localhost", 1_000_600)),
    )
    await gate.drain_all()

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$text:localhost", "$image:localhost"]]


@pytest.mark.asyncio
async def test_voice_transcript_dispatches_without_debounce_wait() -> None:
    """Voice transcripts are complete utterances and skip the media debounce wait."""
    gate, batches = _recording_gate(60.0)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(
        gate,
        key,
        make_pending_event(
            _text_event("$voice:localhost", "voice transcript", 1_000_000),
            nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
            source_kind=VOICE_SOURCE_KIND,
        ),
    )

    await _wait_for(lambda: len(batches) == 1, deadline_seconds=0.1)

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$voice:localhost"]]


@pytest.mark.asyncio
async def test_thread_messages_inside_debounce_window_still_coalesce() -> None:
    """Thread-scoped follow-ups close in time should remain one coalesced turn."""
    gate, batches = _recording_gate(1.0)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _pending(_text_event("$first:localhost", "first", 1_000_000)))
    await _admit_ready(gate, key, _pending(_text_event("$second:localhost", "second", 1_000_600)))

    await gate.drain_all()

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$first:localhost", "$second:localhost"],
    ]
    assert "quick succession" in batches[0].event.body


@pytest.mark.asyncio
async def test_one_agents_messages_for_different_requesters_dispatch_as_separate_turns() -> None:
    """Replies one agent wrote for different humans, or for itself, never form one mixed-requester batch."""
    batches: list[PreparedTurn] = []
    failures: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 1.0,
        is_shutting_down=lambda: False,
        on_dispatch_failure=lambda _room_id, failed: failures.append(list(failed)),
    )
    agent = "@mindroom_research:localhost"
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner(agent))
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    for event_id, requester, timestamp in (
        ("$e1:localhost", "@alice:localhost", 1_000_000),
        ("$e2:localhost", "@bob:localhost", 1_000_200),
        ("$e3:localhost", agent, 1_000_400),
    ):
        event = _text_event(event_id, event_id, timestamp)
        event.sender = agent
        pending = make_pending_event(
            event,
            room,
            source_kind="message",
            facts=make_ingress_facts(agent, acting_requester_id=requester if requester != agent else None),
        )
        await _admit_ready(gate, key, pending)

    await gate.drain_all()

    assert failures == []
    assert [(batch.facts.run_requester_id, list(batch.handled_turn.source_event_ids)) for batch in batches] == [
        ("@alice:localhost", ["$e1:localhost"]),
        ("@bob:localhost", ["$e2:localhost"]),
        (agent, ["$e3:localhost"]),
    ]


@pytest.mark.asyncio
async def test_threaded_media_debounce_uses_trailing_quiet_time() -> None:
    """A later media upload inside the debounce window should extend the quiet deadline."""
    gate, batches = _recording_gate(0.05)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _image_pending("$first:localhost", 1_000_000))
    await asyncio.sleep(0.01)
    await _admit_ready(gate, key, _image_pending("$second:localhost", 1_000_040))
    await asyncio.sleep(0.02)

    assert batches == []

    await _wait_for(
        lambda: (
            [list(batch.handled_turn.source_event_ids) for batch in batches]
            == [["$first:localhost", "$second:localhost"]]
        ),
    )


@pytest.mark.asyncio
async def test_lone_text_dispatches_without_debounce_wait() -> None:
    """A lone text message is a complete utterance and never waits for the debounce window."""
    gate, batches = _recording_gate(60.0)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _pending(_text_event("$text:localhost", "instant", 1_000_000)))

    await _wait_for(lambda: [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$text:localhost"]])
    await gate.drain_all()


@pytest.mark.asyncio
async def test_trailing_caption_closes_media_batch_immediately() -> None:
    """A trailing text caption completes a media batch and flushes before the window expires."""
    gate, batches = _recording_gate(60.0)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _image_pending("$one:localhost", 1_000_000))
    await _admit_ready(gate, key, _image_pending("$two:localhost", 1_000_100))
    await asyncio.sleep(0.05)

    assert batches == []

    await _admit_ready(gate, key, _pending(_text_event("$caption:localhost", "caption", 1_000_200)))

    await _wait_for(
        lambda: (
            [list(batch.handled_turn.source_event_ids) for batch in batches]
            == [["$one:localhost", "$two:localhost", "$caption:localhost"]]
        ),
    )
    await gate.drain_all()


@pytest.mark.asyncio
async def test_only_a_follow_up_backlog_waits_for_its_conversation_to_idle() -> None:
    """A message for a conversation dispatches at once; only follow-ups queued behind its response wait for it."""
    dispatched: list[list[str]] = []
    waited: list[tuple[str, str | None]] = []
    never_idle = asyncio.Event()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        dispatched.append(list(batch.handled_turn.source_event_ids))

    async def wait_for_thread_response_idle(room_id: str, thread_id: str | None) -> None:
        waited.append((room_id, thread_id))
        await never_idle.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_for_thread_response_idle,
    )
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    await _admit_ready(
        gate,
        CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@alice:localhost")),
        make_pending_event(
            _text_event("$message:localhost", "hello", 1_000_000),
            room,
            source_kind=MESSAGE_SOURCE_KIND,
        ),
    )
    await _wait_for(lambda: dispatched == [["$message:localhost"]])
    assert waited == []

    await _admit_ready(
        gate,
        active_follow_up_coalescing_key("!room:localhost", "$thread:localhost"),
        make_pending_event(
            _text_event("$follow-up:localhost", "more", 1_000_001),
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            active_follow_up=True,
        ),
    )
    await _wait_for(lambda: waited == [("!room:localhost", "$thread:localhost")])
    assert dispatched == [["$message:localhost"]]
    never_idle.set()
    await gate.drain_all()
    assert dispatched == [["$message:localhost"], ["$follow-up:localhost"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("for_another_participant", "upload", "waits"),
    [(True, False, False), (None, False, False), (False, False, True), (None, True, True)],
)
async def test_an_agents_message_not_for_this_agent_skips_the_busy_conversations_follow_up_queue(
    *,
    for_another_participant: bool | None,
    upload: bool,
    waits: bool,
) -> None:
    """While a response runs, an agent's text that does not mention this agent dispatches at once, to be settled.

    An agent's message that mentions this agent, and an upload whose caption may still follow, wait as follow-ups.
    """
    dispatched: list[tuple[list[str], bool]] = []
    idle = asyncio.Event()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        dispatched.append((list(batch.handled_turn.source_event_ids), batch.active_follow_up))

    async def wait_for_thread_response_idle(_room_id: str, _thread_id: str | None) -> None:
        await idle.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_for_thread_response_idle,
        active_thread_ids_for_room=lambda _room_id: frozenset({"$thread:localhost"}),
    )
    router = "@mindroom_router:localhost"
    event = (
        _image_event("$reply:localhost", 1_000_000) if upload else _text_event("$reply:localhost", "Done.", 1_000_000)
    )
    event.sender = router
    pending = make_pending_event(
        event,
        nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
        source_kind=IMAGE_SOURCE_KIND if upload else MESSAGE_SOURCE_KIND,
        facts=make_ingress_facts(
            router,
            source_kind=IMAGE_SOURCE_KIND if upload else MESSAGE_SOURCE_KIND,
            sender_entity_name="router",
            requester_entity_name="router",
        ),
    )
    pending.event = replace(pending.event, for_another_participant=for_another_participant)

    await _admit_ready(
        gate,
        CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner(router)),
        pending,
    )
    if waits:
        for _ in range(20):
            await asyncio.sleep(0)
        assert dispatched == []
        idle.set()
        await _wait_for(lambda: dispatched == [(["$reply:localhost"], True)])
    else:
        await _wait_for(lambda: dispatched == [(["$reply:localhost"], False)])
    idle.set()
    await gate.drain_all()


@pytest.mark.asyncio
async def test_an_agents_unmentioned_continuation_waits_with_its_mentioned_message() -> None:
    """The next segment of an agent's split message for this agent, which repeats no mention, waits in the same turn."""
    dispatched: list[tuple[list[str], bool]] = []
    idle = asyncio.Event()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        dispatched.append((list(batch.handled_turn.source_event_ids), batch.active_follow_up))

    async def wait_for_thread_response_idle(_room_id: str, _thread_id: str | None) -> None:
        await idle.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_for_thread_response_idle,
        active_thread_ids_for_room=lambda _room_id: frozenset({"$thread:localhost"}),
    )
    agent = "@mindroom_writer:localhost"
    for event_id, for_another_participant in (("$first:localhost", False), ("$next:localhost", None)):
        event = _text_event(event_id, "part", 1_000_000)
        event.sender = agent
        pending = make_pending_event(
            event,
            nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
            source_kind=MESSAGE_SOURCE_KIND,
            facts=make_ingress_facts(agent, sender_entity_name="writer", requester_entity_name="writer"),
        )
        pending.event = replace(pending.event, for_another_participant=for_another_participant)
        await _admit_ready(
            gate,
            CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner(agent)),
            pending,
        )
    for _ in range(20):
        await asyncio.sleep(0)
    assert dispatched == []
    idle.set()
    await _wait_for(lambda: dispatched == [(["$first:localhost", "$next:localhost"], True)])
    await gate.drain_all()


def _split_reply_segment(
    event_id: str,
    *,
    delivery: str = "turn-1",
    count: int | None = None,
    thread_id: str | None = "$thread:localhost",
    sender_entity_name: str | None = "research",
    origin_server_ts: int = 1_000_000,
) -> PendingEvent:
    """Return one segment of a split reply that research wrote, the first one carrying the segment count."""
    sender = "@mindroom_research:localhost"
    content: dict[str, object] = {
        "body": f"part {event_id}",
        "msgtype": "m.text",
        DURABLE_DELIVERY_ID_KEY: {"principal": sender, "delivery_id": delivery, "stage": "final"},
    }
    if count is not None:
        content[SEGMENT_COUNT_KEY] = count
    if thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    event = nio.RoomMessageText.from_dict(
        {
            "content": content,
            "event_id": event_id,
            "sender": sender,
            "origin_server_ts": origin_server_ts,
            "room_id": "!room:localhost",
            "type": "m.room.message",
        },
    )
    return make_pending_event(
        event,
        nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
        source_kind=MESSAGE_SOURCE_KIND,
        facts=make_ingress_facts(
            sender,
            sender_entity_name=sender_entity_name,
            requester_entity_name=sender_entity_name,
        ),
    )


def _split_reply_gate(batches: list[PreparedTurn]) -> CoalescingGate:
    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    return CoalescingGate(dispatch_turn=dispatch_batch, debounce_seconds=lambda: 0.0, is_shutting_down=lambda: False)


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_id", ["$thread:localhost", None])
async def test_a_split_reply_waits_for_all_its_segments_and_answers_as_its_first(
    thread_id: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first segment of a split reply waits for its continuations and leads the one turn they make together.

    At room level, where each top-level message is otherwise its own turn, the segments still share one.
    """
    monkeypatch.setattr(gate_module, "_SPLIT_REPLY_WAIT_SECONDS", SETTLE_TIMEOUT_SECONDS * 2)
    batches: list[PreparedTurn] = []
    gate = _split_reply_gate(batches)
    key = CoalescingKey("!room:localhost", thread_id, RequesterCoalescingOwner("@mindroom_research:localhost"))

    await _admit_ready(gate, key, _split_reply_segment("$one:localhost", count=3, thread_id=thread_id))
    await _admit_ready(gate, key, _split_reply_segment("$two:localhost", thread_id=thread_id))
    for _ in range(20):
        await asyncio.sleep(0)
    assert batches == []
    await _admit_ready(gate, key, _split_reply_segment("$three:localhost", thread_id=thread_id))

    await _wait_for(lambda: len(batches) == 1, deadline_seconds=SETTLE_TIMEOUT_SECONDS)
    assert list(batches[0].handled_turn.source_event_ids) == ["$one:localhost", "$two:localhost", "$three:localhost"]
    assert batches[0].event.event_id == "$one:localhost"
    assert all(f"part ${name}:localhost" in batches[0].event.body for name in ("one", "two", "three"))
    await gate.drain_all()


@pytest.mark.asyncio
async def test_a_split_reply_missing_a_segment_dispatches_what_arrived_at_its_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A continuation that never arrives holds the reply only until the bound, then the segments that came answer."""
    monkeypatch.setattr(gate_module, "_SPLIT_REPLY_WAIT_SECONDS", 0.05)
    batches: list[PreparedTurn] = []
    gate = _split_reply_gate(batches)
    key = CoalescingKey(
        "!room:localhost",
        "$thread:localhost",
        RequesterCoalescingOwner("@mindroom_research:localhost"),
    )

    await _admit_ready(gate, key, _split_reply_segment("$one:localhost", count=3))
    await _admit_ready(gate, key, _split_reply_segment("$two:localhost"))

    await _wait_for(lambda: len(batches) == 1)
    assert list(batches[0].handled_turn.source_event_ids) == ["$one:localhost", "$two:localhost"]
    assert batches[0].event.event_id == "$one:localhost"
    await gate.drain_all()


def test_a_later_reply_batched_after_a_split_reply_still_addresses_the_turn() -> None:
    """Only a batch that ends inside a split reply answers as that reply's first segment; a later reply leads otherwise."""
    key = CoalescingKey(
        "!room:localhost",
        "$thread:localhost",
        RequesterCoalescingOwner("@mindroom_research:localhost"),
    )
    split = [_split_reply_segment("$one:localhost", count=2), _split_reply_segment("$two:localhost")]
    later = _split_reply_segment("$later:localhost", delivery="turn-2")

    def primary(pending_events: list[PendingEvent]) -> str:
        return build_prepared_turn(key, pending_events, queues_other_run=lambda _identity: False).event.event_id

    assert primary(split) == "$one:localhost"
    assert primary([*split, later]) == "$later:localhost"


@pytest.mark.asyncio
async def test_interleaved_split_replies_that_have_arrived_do_not_wait_for_the_bound() -> None:
    """Two complete replies whose segments interleave in one queue dispatch at once instead of waiting out the bound."""
    batches: list[PreparedTurn] = []
    gate = _split_reply_gate(batches)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@mindroom_research:localhost"))
    for pending in (
        _split_reply_segment("$a1:localhost", count=2, thread_id=None),
        _split_reply_segment("$b1:localhost", delivery="turn-2", count=2, thread_id=None),
        _split_reply_segment("$a2:localhost", thread_id=None),
        _split_reply_segment("$b2:localhost", delivery="turn-2", thread_id=None),
    ):
        await _admit_ready(gate, key, pending)

    async with asyncio.timeout(2):
        await _wait_for(lambda: sum(len(batch.handled_turn.source_event_ids) for batch in batches) == 4)
    await gate.drain_all()


@pytest.mark.asyncio
async def test_shutdown_does_not_wait_for_a_split_replys_missing_segments() -> None:
    """Draining for shutdown dispatches a held split reply at once instead of waiting out its bound."""
    batches: list[PreparedTurn] = []
    gate = _split_reply_gate(batches)
    key = CoalescingKey(
        "!room:localhost",
        "$thread:localhost",
        RequesterCoalescingOwner("@mindroom_research:localhost"),
    )
    await _admit_ready(gate, key, _split_reply_segment("$one:localhost", count=3))
    for _ in range(20):
        await asyncio.sleep(0)
    assert batches == []

    async with asyncio.timeout(2):
        await gate.drain_all()

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$one:localhost"]]


def _open(submission_id: str = "upload-1") -> dict[str, object]:
    return {"id": submission_id, "more": True}


def _final(submission_id: str = "upload-1") -> dict[str, object]:
    return {"id": submission_id, "more": False}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wait_kind", "replacement_kind"),
    [("debounce", "bypass"), ("debounce", "normal"), ("split-reply", "normal"), ("capacity", "normal")],
)
async def test_suspended_room_drain_restarts_at_replacement_front(
    wait_kind: str,
    replacement_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replacement front gets its own submission hold or runs as a bypass, not as the promoted turn."""
    preparing = asyncio.Event()
    release = asyncio.Event()
    batches: list[PreparedTurn] = []

    async def dispatch(batch: PreparedTurn) -> None:
        if batch.event.event_id == "$blocker:localhost":
            preparing.set()
            await release.wait()
        else:
            batches.append(batch)

    gate = CoalescingGate(
        dispatch_turn=dispatch,
        debounce_seconds=lambda: 0.0 if wait_kind == "capacity" else 2.0,
        is_shutting_down=lambda: False,
    )
    upload = _image_pending("$upload:localhost", 1_000_000)
    caption = _pending(_text_event("$caption:localhost", "describe this", 1_000_100))
    if wait_kind == "split-reply":
        upload = _split_reply_segment("$upload:localhost", count=2, thread_id=None)
        upload.facts = replace(upload.facts, source_kind=VOICE_SOURCE_KIND)
        caption = _split_reply_segment("$caption:localhost", thread_id="$upload:localhost")
    room_key = requester_coalescing_key("!room:localhost", None, upload.facts.run_requester_id)
    thread_key = CoalescingKey(room_key.room_id, "$upload:localhost", room_key.owner)
    try:
        if wait_kind == "capacity":
            monkeypatch.setattr(gate_module, "_MAX_ROOT_PREPARATIONS", 1)
            blocker_key = CoalescingKey("!other:localhost", None, room_key.owner)
            await _admit_ready(gate, blocker_key, _pending(_text_event("$blocker:localhost", "prepare", 900_000)))
            await asyncio.wait_for(preparing.wait(), timeout=1)

        receipt_time = time.monotonic() - 0.1
        await _admit_ready(gate, room_key, upload, receipt_time=receipt_time)
        room_gate = gate._gates[room_key]
        await _wait_for(lambda: room_gate.deadline is not None)
        drain_task = room_gate.drain_task

        replacement = (
            _pending(_text_event("$next:localhost", "/goal", 1_040_000))
            if replacement_kind == "bypass"
            else _image_pending("$next:localhost", 1_040_000, submission=_open("next"))
        )
        # Both events fit the old receipt cutoff, but the replacement starts a different send burst.
        replacement_receipt = receipt_time + (0.01 if wait_kind == "split-reply" else 0)
        await _admit_ready(gate, room_key, replacement, receipt_time=replacement_receipt)
        await _admit_ready(gate, thread_key, caption)
        release.set()

        if replacement_kind == "normal":
            await _wait_for(lambda: room_gate.deadline == replacement_receipt + gate_module._SUBMISSION_WAIT_SECONDS)
            assert room_gate.drain_task is drain_task
            assert not any(batch.coalescing_key == room_key for batch in batches)
            final = _pending(_text_event("$final:localhost", "next caption", 1_040_100, submission=_final("next")))
            await _admit_ready(gate, room_key, final)

        await _wait_for(lambda: len(batches) == 2)
        expected_room = (
            ("$next:localhost",) if replacement_kind == "bypass" else ("$next:localhost", "$final:localhost")
        )
        assert {batch.coalescing_key: batch.handled_turn.source_event_ids for batch in batches} == {
            room_key: expected_room,
            thread_key: ("$upload:localhost", "$caption:localhost"),
        }
    finally:
        release.set()
        await gate.drain_all()


@pytest.mark.asyncio
async def test_open_submission_waits_past_the_debounce_for_its_threaded_caption() -> None:
    """A room-root upload that says more is coming waits past the debounce for the caption threaded under it."""
    gate, batches = _recording_gate(0.05)
    owner = RequesterCoalescingOwner("@user:localhost")
    room_key = CoalescingKey("!room:localhost", None, owner)
    thread_key = CoalescingKey("!room:localhost", "$video:localhost", owner)

    await _admit_ready(gate, room_key, _image_pending("$video:localhost", 1_000_000, submission=_open()))
    await _admit_ready(gate, room_key, _voice_pending("$voice:localhost", "look", 1_000_040, submission=_open()))
    await asyncio.sleep(0.15)
    assert batches == []

    await _admit_ready(
        gate,
        thread_key,
        _pending(_text_event("$caption:localhost", "what happens here?", 1_003_200, submission=_final())),
    )

    await _wait_for(lambda: _dispatched_source_count(batches) == 3)
    assert len(batches) == 1
    assert batches[0].coalescing_key.thread_id == "$video:localhost"
    assert list(batches[0].handled_turn.source_event_ids) == [
        "$video:localhost",
        "$voice:localhost",
        "$caption:localhost",
    ]
    await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_id", ["$thread:localhost", None])
async def test_final_marked_media_dispatches_without_debounce(thread_id: str | None) -> None:
    """The last event of a submission completes it, so an upload that ends one does not wait for the debounce."""
    gate, batches = _recording_gate(60.0)
    owner = RequesterCoalescingOwner("@user:localhost")
    key = CoalescingKey("!room:localhost", thread_id, owner)

    await _admit_ready(gate, key, _image_pending("$one:localhost", 1_000_000, submission=_open()))
    await _admit_ready(gate, key, _image_pending("$two:localhost", 1_000_400, submission=_final()))

    await _wait_for(
        lambda: (
            [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$one:localhost", "$two:localhost"]]
        ),
    )
    await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("opening_busy", "closing_busy"),
    [
        pytest.param(False, False, id="idle"),
        pytest.param(True, False, id="busy-to-idle"),
        pytest.param(False, True, id="idle-to-busy"),
    ],
)
async def test_marked_goal_closer_releases_thread_submission(*, opening_busy: bool, closing_busy: bool) -> None:
    """The goal goes to the photo's queue and ends its hold, but dispatches as its own turn."""
    idle = asyncio.Event()
    batches: list[PreparedTurn] = []
    key = requester_coalescing_key("!room:localhost", "$thread:localhost", "@user:localhost")
    follow_up = active_follow_up_coalescing_key(key.room_id, key.thread_id)

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    async def wait_for_idle(_room: str, _thread: str | None) -> None:
        await idle.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 60.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_for_idle,
        active_thread_ids_for_room=lambda _: () if idle.is_set() else (key.thread_id,),
    )
    photo, goal = "$photo:localhost", "$goal:localhost"
    opening = _image_pending(photo, 1_000_000, submission=_open())
    closing = _pending(_text_event(goal, "/goal Review this photo", 1_000_100, submission=_final()))
    for pending in (opening, closing):
        pending.facts = replace(pending.facts, physical_sender_is_human=True)
    closing.event = replace(closing.event, for_another_participant=False)
    opening_key = follow_up if opening_busy else key
    if not opening_busy:
        idle.set()

    try:
        with capture_logs() as logs:
            await _admit_ready(gate, key, opening)
            idle.set()
            await _wait_for(lambda: gate._gates[opening_key].deadline is not None)
            assert not batches
            if opening_busy:
                bob = "@bob:localhost"
                bob_key = requester_coalescing_key(key.room_id, key.thread_id, bob)
                other = _pending(
                    _text_event("$bob:localhost", "/goal Plan this week", 1_000_050, sender=bob, submission=_final()),
                )
                other.facts = replace(other.facts, physical_sender_is_human=True)
                await _admit_ready(gate, bob_key, other)
                await _wait_for(lambda: len(batches) == 1)
                unrelated = batches.pop()
                assert unrelated.handled_turn.source_event_ids == (other.event.event_id,)
                assert unrelated.coalescing_key == bob_key
                assert not unrelated.active_follow_up
            if closing_busy:
                idle.clear()
            await _admit_ready(gate, key, closing)
            idle.set()
            await _wait_for(lambda: len(batches) == 2, deadline_seconds=2.0)

        assert [batch.handled_turn.source_event_ids for batch in batches] == [(photo,), (goal,)]
        assert [batch.coalescing_key for batch in batches] == [opening_key, opening_key]
        assert [batch.active_follow_up for batch in batches] == [opening_busy, opening_busy]
        assert [batch.event.for_another_participant for batch in batches] == [None, False]
        assert batches[1].handled_turn.disposition_for() is SourceDisposition.GOAL
        assert not any(log["event"] == "coalescing_gate_submission_timed_out" for log in logs)
    finally:
        idle.set()
        await gate.drain_all()


@pytest.mark.asyncio
async def test_marked_goal_closes_submission_before_marker_reuse() -> None:
    """A later reuse of the marker cannot append to a submission that the command already closed."""
    gate, batches = _recording_gate(60.0)
    key = requester_coalescing_key("!room:localhost", "$thread:localhost", "@user:localhost")
    photo, goal, later = "$photo:localhost", "$goal:localhost", "$later:localhost"
    await _admit_ready(gate, key, _image_pending(photo, 1_000_000, submission=_open()))
    closing = _pending(_text_event(goal, "/goal Review this photo", 1_000_100, submission=_final()))
    await _admit_ready(gate, key, closing)
    await _admit_ready(gate, key, _image_pending(later, 1_000_200, submission=_final()))

    try:
        await _wait_for(lambda: len(batches) == 3)
        assert [batch.handled_turn.source_event_ids for batch in batches] == [(photo,), (goal,), (later,)]
    finally:
        await gate.drain_all()


@pytest.mark.asyncio
async def test_open_submission_dispatches_what_arrived_at_its_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """A submission whose last event never arrives holds only until the bound, then what came answers, logged."""
    monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", 0.4)
    gate, batches = _recording_gate(60.0)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))

    with capture_logs() as logs:
        await _admit_ready(gate, key, _image_pending("$one:localhost", 1_000_000, submission=_open()))
        await asyncio.sleep(0.25)
        await _admit_ready(gate, key, _image_pending("$two:localhost", 1_000_250, submission=_open()))
        # Past the first event's bound (0.4 s), before the second's (0.65 s): the bound slides with each event.
        await asyncio.sleep(0.25)
        assert batches == []
        assert not [log for log in logs if log["event"] == "coalescing_gate_submission_timed_out"]
        await _admit_ready(gate, key, _image_pending("$independent:localhost", 1_000_500))
        await _wait_for(lambda: len(batches) == 1, deadline_seconds=1.0)

    assert list(batches[0].handled_turn.source_event_ids) == ["$one:localhost", "$two:localhost"]
    timed_out = [log for log in logs if log["event"] == "coalescing_gate_submission_timed_out"]
    assert len(timed_out) == 1
    assert timed_out[0]["submission_id"] == "upload-1"
    assert timed_out[0]["pending_count"] == 2
    await _admit_ready(gate, key, _pending(_text_event("$caption:localhost", "caption", 1_000_800)))
    await gate.drain_all()
    assert batches[-1].handled_turn.source_event_ids == ("$independent:localhost", "$caption:localhost")


@pytest.mark.asyncio
async def test_shutdown_does_not_wait_for_an_open_submission() -> None:
    """Draining for shutdown dispatches an open submission at once instead of waiting out its bound."""
    gate, batches = _recording_gate(1.0)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    await _admit_ready(gate, key, _image_pending("$one:localhost", 1_000_000, submission=_open()))
    for _ in range(20):
        await asyncio.sleep(0)
    assert batches == []

    async with asyncio.timeout(2):
        await gate.drain_all()

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$one:localhost"]]


@pytest.mark.parametrize(
    "marker",
    [
        "upload-1",
        ["upload-1", True],
        {"more": True},
        {"id": "", "more": True},
        {"id": 7, "more": True},
        {"id": "upload-1", "more": "true"},
        {"id": "upload-1", "more": 1},
    ],
)
def test_malformed_submission_marker_is_no_marker(marker: object) -> None:
    """Only a mapping with a non-empty string id and a bool ``more`` is a submission marker."""
    assert submission_marker(_image_pending("$one:localhost", 1_000_000, submission=marker)) is None


def test_submission_marker_reads_a_missing_more_as_final() -> None:
    """A marker without ``more`` ends its submission."""
    marked = _image_pending("$one:localhost", 1_000_000, submission={"id": "upload-1"})

    assert submission_marker(marked) == ("upload-1", False)
    assert submission_marker(_image_pending("$two:localhost", 1_000_000, submission=_open())) == ("upload-1", True)
    assert submission_marker(_image_pending("$three:localhost", 1_000_000)) is None
    assert submission_marker_from_source("not-a-mapping") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "marker",
    ["upload-1", {"more": True}, {"id": "", "more": True}, {"id": "upload-1", "more": "yes"}],
)
async def test_malformed_submission_marker_is_ignored(marker: object) -> None:
    """Media with a malformed marker waits the debounce window as unmarked media does, not the submission bound."""
    gate, batches = _recording_gate(0.05)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _image_pending("$one:localhost", 1_000_000, submission=marker))
    for _ in range(20):
        await asyncio.sleep(0)
    assert batches == []

    await _wait_for(lambda: [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$one:localhost"]])
    await gate.drain_all()


def test_events_of_one_submission_are_sent_together_despite_their_origin_gap() -> None:
    """The room-level burst rule treats one submission's events as sent together, and nothing else beyond the window."""
    first = _image_pending("$one:localhost", 1_000_000, submission=_open())
    same = _image_pending("$two:localhost", 1_005_000, submission=_final())
    other = _image_pending("$three:localhost", 1_005_000, submission=_final("upload-2"))
    unmarked = _image_pending("$four:localhost", 1_005_000)

    assert pending_events_sent_together(first, same, window_seconds=1.0)
    assert not pending_events_sent_together(first, other, window_seconds=1.0)
    assert not pending_events_sent_together(first, unmarked, window_seconds=1.0)


@pytest.mark.asyncio
async def test_submission_events_share_a_room_level_turn_despite_origin_gap() -> None:
    """At room level, one submission's uploads share a turn even when sync lag spreads their send times."""
    gate, batches = _recording_gate(0.05)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _image_pending("$one:localhost", 1_000_000, submission=_open()))
    await asyncio.sleep(0.1)
    await _admit_ready(gate, key, _image_pending("$two:localhost", 1_005_000, submission=_final()))

    await _wait_for(lambda: _dispatched_source_count(batches) == 2)
    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$one:localhost", "$two:localhost"]]
    await gate.drain_all()


@pytest.mark.asyncio
async def test_text_dispatches_immediately_while_the_senders_other_submission_is_open() -> None:
    """An open submission holds only itself: the sender's plain text elsewhere still dispatches at once."""
    gate, batches = _recording_gate(60.0)
    owner = RequesterCoalescingOwner("@user:localhost")
    upload_key = CoalescingKey("!room:localhost", "$upload-thread:localhost", owner)
    text_key = CoalescingKey("!room:localhost", "$other-thread:localhost", owner)

    await _admit_ready(gate, upload_key, _image_pending("$upload:localhost", 1_000_000, submission=_open()))
    await _admit_ready(gate, text_key, _pending(_text_event("$text:localhost", "unrelated", 1_000_500)))

    await _wait_for(lambda: [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$text:localhost"]])
    assert gate.has_pending_source_event("$upload:localhost")
    await gate.drain_all()
    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$text:localhost"],
        ["$upload:localhost"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("upload", [False, True], ids=["text", "upload"])
@pytest.mark.parametrize("backlog", [False, True], ids=["live-text", "queued-send"])
async def test_later_open_submission_does_not_delay_completed_turn(*, upload: bool, backlog: bool) -> None:
    """A complete turn dispatches before the next submission's final event arrives."""
    gate, batches = _recording_gate(60.0)
    room_id, thread_id = "!room:localhost", "$thread:localhost"
    key = (
        active_follow_up_coalescing_key(room_id, thread_id)
        if backlog
        else requester_coalescing_key(room_id, thread_id, "@user:localhost")
    )
    first_id, open_id, final_id = "$text:localhost", "$open:localhost", "$final:localhost"
    opening = (
        _image_pending(open_id, 1_000_100, submission=_open())
        if upload
        else _pending(_text_event(open_id, "more to come", 1_000_100, submission=_open()))
    )

    try:
        # Queue both events before the drain first inspects the run.
        await _admit_ready(
            gate,
            key,
            _pending(_text_event(first_id, "hello", 1_000_000, submission=_final("earlier") if backlog else None)),
        )
        await _admit_ready(gate, key, opening)
        await _wait_for(lambda: bool(batches), deadline_seconds=1.0)
        assert [batch.handled_turn.source_event_ids for batch in batches] == [(first_id,)]
        assert gate.has_pending_source_event(open_id)

        await _admit_ready(gate, key, _pending(_text_event(final_id, "caption", 1_000_200, submission=_final())))
        await _wait_for(lambda: len(batches) == 2, deadline_seconds=1.0)
        assert batches[1].handled_turn.source_event_ids == (open_id, final_id)
    finally:
        await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("upload", [False, True], ids=["text", "upload"])
@pytest.mark.parametrize("with_follow_up", [False, True], ids=["submission-only", "with-unrelated"])
async def test_open_submission_stays_together_behind_an_in_flight_reply(*, upload: bool, with_follow_up: bool) -> None:
    """A running reply must not send the queued submission's caption to a different gate."""
    idle = asyncio.Event()
    idle.set()
    release_reply = asyncio.Event()
    batches: list[PreparedTurn] = []
    key = requester_coalescing_key("!room:localhost", "$thread:localhost", "@user:localhost")
    first_id, open_id, final_id = "$text:localhost", "$open:localhost", "$final:localhost"
    unrelated_id = "$unrelated:localhost"
    opening = (
        _image_pending(open_id, 1_000_100, submission=_open())
        if upload
        else _pending(_text_event(open_id, "more to come", 1_000_100, submission=_open()))
    )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)
        if batch.handled_turn.source_event_ids == (first_id,):
            idle.clear()
            await release_reply.wait()
            idle.set()

    async def wait_for_idle(_room_id: str, _thread_id: str | None) -> None:
        await idle.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 60.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_for_idle,
        active_thread_ids_for_room=lambda _room_id: frozenset() if idle.is_set() else frozenset({key.thread_id}),
    )

    try:
        await _admit_ready(gate, key, _pending(_text_event(first_id, "hello", 1_000_000)))
        await _admit_ready(gate, key, opening)
        await _wait_for(lambda: not idle.is_set(), deadline_seconds=1.0)
        assert [batch.handled_turn.source_event_ids for batch in batches] == [(first_id,)]

        if with_follow_up:
            await _admit_ready(gate, key, _pending(_text_event(unrelated_id, "unrelated", 1_000_200)))
        await _admit_ready(gate, key, _pending(_text_event(final_id, "caption", 1_000_300, submission=_final())))
        release_reply.set()
        expected_count = 3 if with_follow_up else 2
        await _wait_for(lambda: len(batches) >= expected_count, deadline_seconds=1.0)
    finally:
        release_reply.set()
        await gate.drain_all()

    expected = [((open_id, final_id), False)]
    if with_follow_up:
        expected.append(((unrelated_id,), True))
    assert sorted((batch.handled_turn.source_event_ids, batch.active_follow_up) for batch in batches[1:]) == expected


@pytest.mark.asyncio
async def test_submission_continuation_joins_a_follow_up_still_queued_at_idle() -> None:
    """An idle notification can wake the follow-up drain after the next admission has already arrived."""
    idle = asyncio.Event()
    waiting_for_idle = asyncio.Event()
    batches: list[PreparedTurn] = []
    key = requester_coalescing_key("!room:localhost", "$thread:localhost", "@user:localhost")
    open_id, final_id = "$open:localhost", "$final:localhost"

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    async def wait_for_idle(_room_id: str, _thread_id: str | None) -> None:
        waiting_for_idle.set()
        await idle.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 60.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_for_idle,
        active_thread_ids_for_room=lambda _room_id: frozenset() if idle.is_set() else frozenset({key.thread_id}),
    )

    try:
        await _admit_ready(gate, key, _image_pending(open_id, 1_000_000, submission=_open()))
        await asyncio.wait_for(waiting_for_idle.wait(), timeout=1)
        assert not batches

        idle.set()
        # Admission is synchronous: admit the caption before the woken drain can claim the opening.
        await _admit_ready(gate, key, _pending(_text_event(final_id, "caption", 1_000_100, submission=_final())))
        await _wait_for(lambda: _dispatched_source_count(batches) == 2, deadline_seconds=1.0)
    finally:
        idle.set()
        await gate.drain_all()

    assert [batch.handled_turn.source_event_ids for batch in batches] == [(open_id, final_id)]
    assert batches[0].active_follow_up


@pytest.mark.asyncio
async def test_an_edited_queued_caption_stays_in_its_submission() -> None:
    """Editing a submission's queued caption keeps it with its upload, at room level across a wide origin gap."""
    gate, batches = _recording_gate(0.05)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _image_pending("$root:localhost", 1_000_000, submission=_open()))
    await asyncio.sleep(0.1)
    caption = _text_event("$caption:localhost", "caption", 1_003_200, submission=_final())
    await _admit_ready(gate, key, _pending(caption))
    assert gate.apply_pending_edit(
        room_id="!room:localhost",
        source_event_id="$caption:localhost",
        sender="@user:localhost",
        body="edited caption",
        new_content={"msgtype": "m.text", "body": "edited caption"},
        for_another_participant=None,
    )

    await _wait_for(lambda: _dispatched_source_count(batches) == 2)
    (batch,) = batches
    assert list(batch.handled_turn.source_event_ids) == ["$root:localhost", "$caption:localhost"]
    assert batch.handled_turn.source_event_prompts["$caption:localhost"] == "edited caption"
    await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_name", "original_value", "edited_value"),
    [
        (SUBMISSION_CONTENT_KEY, {"id": "upload-1", "more": False}, {"id": "upload-2", "more": True}),
        (
            THREAD_MODEL_CONTENT_KEY,
            {"version": 1, "runtime_user_id": "@mindroom:localhost", "runtime_device_id": "DEVICE", "model": "large"},
            {"version": 1, "runtime_user_id": "@mindroom:localhost", "runtime_device_id": "DEVICE", "model": "small"},
        ),
    ],
)
@pytest.mark.parametrize("has_original", [False, True])
@pytest.mark.parametrize("has_edit", [False, True])
async def test_an_edit_of_a_queued_message_keeps_its_original_composer_metadata(
    key_name: str,
    original_value: dict[str, object],
    edited_value: dict[str, object],
    has_original: bool,
    has_edit: bool,
) -> None:
    """An edit can neither add, remove, nor change submission membership or the original model pick."""
    gate, _batches = _recording_gate(60.0)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    original = _text_event("$queued:localhost", "hi", 1_000_000)
    if has_original:
        original.source["content"][key_name] = original_value
    await _admit_ready(gate, key, _pending(original))
    edited: dict[str, object] = {"msgtype": "m.text", "body": "hello"}
    if has_edit:
        edited[key_name] = edited_value

    assert gate.apply_pending_edit(
        room_id="!room:localhost",
        source_event_id="$queued:localhost",
        sender="@user:localhost",
        body="hello",
        new_content=edited,
        for_another_participant=None,
    )
    (pending,) = gate._queued_pending_events(key)
    assert pending.event.body == "hello"
    assert pending.event.source["content"].get(key_name) == (original_value if has_original else None)
    await gate.drain_all()


@pytest.mark.asyncio
async def test_edit_cannot_give_an_opening_model_pick_a_replacement_relation() -> None:
    """Folding an edit cannot turn a relation-free opening pick into an ignored replacement."""
    gate, _ = _recording_gate(60.0)
    key = requester_coalescing_key("!room:localhost", None, "@user:localhost")
    original = _text_event("$opening:localhost", "hi", 1_000_000)
    original.source["content"][THREAD_MODEL_CONTENT_KEY] = {
        "version": 1,
        "runtime_user_id": "@mindroom:localhost",
        "runtime_device_id": "DEVICE",
        "model": "large",
    }
    await _admit_ready(gate, key, _pending(original))
    assert gate.apply_pending_edit(
        room_id=key.room_id,
        source_event_id=original.event_id,
        sender=original.sender,
        body="edited",
        new_content={
            "msgtype": "m.text",
            "body": "edited",
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$old"},
        },
        for_another_participant=None,
    )
    batch = build_prepared_turn(key, list(gate._queued_pending_events(key)), queues_other_run=nothing_else_queued)
    assert batch.thread_model_choice is not None
    assert batch.thread_model_choice.model == "large"
    await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("later_thread_id", "later_submission_id"),
    [(None, None), (None, "upload-2"), ("$other-thread:localhost", None), ("$other-thread:localhost", "upload-2")],
)
async def test_an_expired_submission_does_not_wait_for_later_lane_work(
    monkeypatch: pytest.MonkeyPatch,
    later_thread_id: str | None,
    later_submission_id: str | None,
) -> None:
    """At its bound a submission answers what was admitted, without waiting on unrelated or other-submission work."""
    monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", 0.05)
    gate, batches = _recording_gate(60.0)
    owner = RequesterCoalescingOwner("@user:localhost")
    key = CoalescingKey("!room:localhost", "$thread:localhost", owner)
    release = asyncio.Event()

    with capture_logs() as logs:
        await _admit_ready(gate, key, _image_pending("$upload:localhost", 1_000_000, submission=_open()))
        await asyncio.sleep(0.02)
        later_slot = gate.enter_lane(
            ReceiptLaneKey(room_id=key.room_id, sender_id=owner.requester_user_id),
            submission_id=later_submission_id,
        )
        if later_thread_id is not None:
            sub = _final(later_submission_id) if later_submission_id is not None else None
            later = _image_pending("$later:localhost", 1_000_020, submission=sub)
            gate.submit_lane_slot(
                later_slot,
                key=CoalescingKey("!room:localhost", later_thread_id, owner),
                source_event_id="$later:localhost",
                ready_task=asyncio.create_task(_ready_after(release, later)),
                submission_id=later_submission_id,
            )
        # Otherwise the later event's conversation is still being looked up.
        await _wait_for(
            lambda: [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$upload:localhost"]],
        )

    assert not later_slot.settled.is_set()
    assert len([log for log in logs if log["event"] == "coalescing_gate_submission_timed_out"]) == 1
    if later_thread_id is None:
        gate.release_lane_slot(later_slot)
    release.set()
    await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("release_slot", [False, True], ids=["admit", "release"])
async def test_expired_submission_waits_for_unloaded_same_submission_slot(
    monkeypatch: pytest.MonkeyPatch,
    *,
    release_slot: bool,
) -> None:
    """A final event resolving its conversation holds the batch past the bound, unless released."""
    monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", 0.05)
    gate, batches = _recording_gate(60.0)
    key = requester_coalescing_key("!room:localhost", "$thread:localhost", "@user:localhost")
    lane = ReceiptLaneKey(room_id=key.room_id, sender_id="@user:localhost")
    receipt_time = time.monotonic() - 1.0  # Already past the quiet deadline, without sleeping for it.
    wait = AsyncMock(wraps=gate._wait_for_lane_slots)
    monkeypatch.setattr(gate, "_wait_for_lane_slots", wait)
    root_id, final_id = "$upload:localhost", "$caption:localhost"

    with capture_logs() as logs:
        await _admit_ready(gate, key, _image_pending(root_id, 1_000_000, submission=_open()), receipt_time=receipt_time)
        slot = gate.enter_lane(lane, receipt_time=receipt_time + 0.01, submission_id="upload-1")
        try:
            await _wait_for(lambda: wait.await_count > 0 or bool(batches))
            assert batches == []
            assert slot.delivery is None

            if release_slot:
                gate.release_lane_slot(slot)
            else:
                final = _pending(_text_event(final_id, "caption", 1_000_010, submission=_final()))
                gate.submit_lane_slot(slot, key=key, source_event_id=final_id, ready_result=ReadyPendingEvent(final))
            await _wait_for(lambda: bool(batches))
        finally:
            gate.release_lane_slot(slot)
            await gate.drain_all()

    expected_ids = (root_id,) if release_slot else (root_id, final_id)
    assert [batch.handled_turn.source_event_ids for batch in batches] == [expected_ids]
    assert [log["submission_id"] for log in logs if log["event"] == "coalescing_gate_submission_timed_out"] == (
        ["upload-1"] if release_slot else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upload_thread_id", "voice_thread_id", "via_ready_caption"),
    [
        (None, "$upload:localhost", False),
        ("$thread:localhost", "$thread:localhost", False),
        ("$thread:localhost", "$thread:localhost", True),
    ],
)
async def test_open_submission_waits_past_bound_for_in_flight_same_submission_slot(
    monkeypatch: pytest.MonkeyPatch,
    upload_thread_id: str | None,
    voice_thread_id: str,
    *,
    via_ready_caption: bool,
) -> None:
    """An open submission waits past its bound for a same-submission voice or ready-in-lane caption."""
    monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", 0.05)
    gate, batches = _recording_gate(60.0)
    owner = RequesterCoalescingOwner("@user:localhost")
    lane_key = ReceiptLaneKey(room_id="!room:localhost", sender_id=owner.requester_user_id)
    follow_key = CoalescingKey("!room:localhost", voice_thread_id, owner)
    release = asyncio.Event()

    with capture_logs() as logs:
        await _admit_ready(
            gate,
            CoalescingKey("!room:localhost", upload_thread_id, owner),
            _image_pending("$upload:localhost", 1_000_000, submission=_open()),
        )
        slot = gate.enter_lane(lane_key, submission_id=None if via_ready_caption else "upload-1")
        if via_ready_caption:
            gate.submit_lane_slot(
                slot,
                key=CoalescingKey("!room:localhost", "$other:localhost", owner),
                source_event_id="$blocker:localhost",
                ready_task=asyncio.create_task(_none_after(release)),
            )
            caption_slot = gate.enter_lane(lane_key)
            caption = _pending(_text_event("$follow:localhost", "caption", 1_000_380, submission=_final()))
            gate.submit_lane_slot(
                caption_slot,
                key=follow_key,
                source_event_id="$follow:localhost",
                ready_result=ReadyPendingEvent(pending_event=caption),
            )
            assert caption_slot.delivery is not None
            assert caption_slot.delivery.submission_id == "upload-1"
        else:
            voice = _voice_pending("$follow:localhost", "what happens here?", 1_000_380, submission=_final())
            gate.submit_lane_slot(
                slot,
                key=follow_key,
                source_event_id="$follow:localhost",
                ready_task=asyncio.create_task(_ready_after(release, voice)),
            )
            assert slot.delivery is not None
            assert slot.delivery.submission_id == "upload-1"
        await asyncio.sleep(0.12)
        assert batches == []
        assert not [log for log in logs if log["event"] == "coalescing_gate_submission_timed_out"]

        release.set()
        await _wait_for(lambda: _dispatched_source_count(batches) == 2)

    assert len(batches) == 1
    assert batches[0].coalescing_key.thread_id == voice_thread_id
    assert list(batches[0].handled_turn.source_event_ids) == ["$upload:localhost", "$follow:localhost"]
    assert not [log for log in logs if log["event"] == "coalescing_gate_submission_timed_out"]
    await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("voice_more", [None, True])
async def test_open_submission_flushes_once_when_in_flight_same_submission_slot_stays_open(
    monkeypatch: pytest.MonkeyPatch,
    voice_more: bool | None,
) -> None:
    """Settling to None or an expired more=True after the bound flushes once and logs one timeout."""
    monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", 0.05)
    gate, batches = _recording_gate(60.0)
    owner = RequesterCoalescingOwner("@user:localhost")
    key = CoalescingKey("!room:localhost", "$thread:localhost", owner)
    release = asyncio.Event()
    voice = _voice_pending("$voice:localhost", "still more", 1_000_380, submission=_open())
    ready_task = asyncio.create_task(_none_after(release) if voice_more is None else _ready_after(release, voice))
    expected_ids = ["$upload:localhost"] if voice_more is None else ["$upload:localhost", "$voice:localhost"]

    with capture_logs() as logs:
        await _admit_ready(gate, key, _image_pending("$upload:localhost", 1_000_000, submission=_open()))
        voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=owner.requester_user_id))
        gate.submit_lane_slot(
            voice_slot,
            key=key,
            source_event_id="$voice:localhost",
            ready_task=ready_task,
            submission_id="upload-1",
        )
        await asyncio.sleep(0.12)
        assert batches == []
        assert not [log for log in logs if log["event"] == "coalescing_gate_submission_timed_out"]

        release.set()
        await _wait_for(lambda: [list(batch.handled_turn.source_event_ids) for batch in batches] == [expected_ids])

    timed_out = [log for log in logs if log["event"] == "coalescing_gate_submission_timed_out"]
    assert len(timed_out) == 1
    assert timed_out[0]["submission_id"] == "upload-1"
    assert timed_out[0]["pending_count"] == len(expected_ids)
    await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upload_thread_id", "voice_thread_id"),
    [(None, "$upload:localhost"), ("$thread:localhost", "$thread:localhost")],
)
async def test_completed_submission_after_bound_does_not_wait_for_later_unresolved_voice(
    monkeypatch: pytest.MonkeyPatch,
    upload_thread_id: str | None,
    voice_thread_id: str,
) -> None:
    """Once an overdue submission's final voice settles, it dispatches without waiting on later unrelated lane work."""
    monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", 0.05)
    gate, batches = _recording_gate(60.0)
    owner = RequesterCoalescingOwner("@user:localhost")
    lane_key = ReceiptLaneKey(room_id="!room:localhost", sender_id=owner.requester_user_id)
    release_voice_a = asyncio.Event()
    release_voice_b = asyncio.Event()

    with capture_logs() as logs:
        await _admit_ready(
            gate,
            CoalescingKey("!room:localhost", upload_thread_id, owner),
            _image_pending("$upload:localhost", 1_000_000, submission=_open()),
        )
        voice_a_slot = gate.enter_lane(lane_key)
        voice_a = _voice_pending("$voice-a:localhost", "first submission", 1_000_380, submission=_final())
        gate.submit_lane_slot(
            voice_a_slot,
            key=CoalescingKey("!room:localhost", voice_thread_id, owner),
            source_event_id="$voice-a:localhost",
            ready_task=asyncio.create_task(_ready_after(release_voice_a, voice_a)),
            submission_id="upload-1",
        )
        other_slot = gate.enter_lane(lane_key)
        voice_b = _voice_pending("$voice-b:localhost", "other thread", 1_000_500)
        gate.submit_lane_slot(
            other_slot,
            key=CoalescingKey("!room:localhost", "$other-thread:localhost", owner),
            source_event_id="$voice-b:localhost",
            ready_task=asyncio.create_task(_ready_after(release_voice_b, voice_b)),
        )
        await asyncio.sleep(0.12)
        assert batches == []

        release_voice_a.set()
        await _wait_for(lambda: _dispatched_source_count(batches) == 2)

    assert not other_slot.settled.is_set()
    assert len(batches) == 1
    assert batches[0].coalescing_key.thread_id == voice_thread_id
    assert list(batches[0].handled_turn.source_event_ids) == ["$upload:localhost", "$voice-a:localhost"]
    assert not [log for log in logs if log["event"] == "coalescing_gate_submission_timed_out"]
    release_voice_b.set()
    await gate.drain_all()


@pytest.mark.asyncio
async def test_plain_text_is_not_held_by_an_open_upload_for_another_participant() -> None:
    """Text for this agent queued just before an open upload for another participant is its own turn and answers at once."""
    gate, batches = _recording_gate(60.0)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    text = _pending(_text_event("$text:localhost", "hello", 1_000_000))
    text.event = replace(text.event, for_another_participant=False)
    upload = _image_pending("$upload:localhost", 1_000_100, submission=_open())
    upload.event = replace(upload.event, for_another_participant=True)

    await _admit_ready(gate, key, text)
    await _admit_ready(gate, key, upload)

    await _wait_for(lambda: [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$text:localhost"]])
    assert gate.has_pending_source_event("$upload:localhost")
    await gate.drain_all()
    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$text:localhost"],
        ["$upload:localhost"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("sender_entity_name", "delivery"), [(None, "turn-1"), ("research", "turn-2")])
async def test_only_a_managed_senders_own_continuations_join_its_split_reply(
    sender_entity_name: str | None,
    delivery: str,
) -> None:
    """A person's message claiming a segment count is not held, and another delivery's text does not complete the reply."""
    batches: list[PreparedTurn] = []
    gate = _split_reply_gate(batches)
    key = CoalescingKey(
        "!room:localhost",
        "$thread:localhost",
        RequesterCoalescingOwner("@mindroom_research:localhost"),
    )

    first = _split_reply_segment("$one:localhost", count=2, sender_entity_name=sender_entity_name)
    await _admit_ready(gate, key, first)
    if sender_entity_name is None:
        await _wait_for(lambda: len(batches) == 1)
    else:
        await _admit_ready(gate, key, _split_reply_segment("$other:localhost", delivery=delivery))
        for _ in range(20):
            await asyncio.sleep(0)
        assert batches == []
    await gate.drain_all()
    assert batches[0].handled_turn.source_event_ids[0] == "$one:localhost"


@pytest.mark.asyncio
async def test_active_follow_up_backlog_ignores_debounce_gaps_after_idle() -> None:
    """Same-target follow-ups flush in order as one turn per consecutive requester run."""
    calls: list[tuple[list[str], str, str]] = []
    idle = asyncio.Event()
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append((list(batch.handled_turn.source_event_ids), batch.facts.run_requester_id, batch.event.body))

    async def wait_for_thread_response_idle(room_id: str, thread_id: str | None) -> None:
        if (room_id, thread_id) == (key.room_id, key.thread_id):
            await idle.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.01,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_for_thread_response_idle,
    )

    for event_id, body, requester_user_id in (
        ("$a1:localhost", "first follow-up", "@alice:localhost"),
        ("$a2:localhost", "more detail", "@alice:localhost"),
        ("$b1:localhost", "extra context", "@bob:localhost"),
        ("$a3:localhost", "reply to bob", "@alice:localhost"),
    ):
        await _admit_ready(
            gate,
            key,
            make_pending_event(
                _text_event(event_id, body, 1_000_000),
                nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
                source_kind=MESSAGE_SOURCE_KIND,
                requester_user_id=requester_user_id,
                active_follow_up=True,
            ),
        )
        await asyncio.sleep(0.03)

    assert calls == []

    idle.set()
    await _wait_for(lambda: len(calls) == 3)

    assert calls == [
        (
            ["$a1:localhost", "$a2:localhost"],
            "@alice:localhost",
            "Messages arrived while the previous response was still running. "
            "They are in chat timeline order. Respond once to the combined context:\n\n"
            "<queued_messages>\n"
            '<msg event_id="$a1:localhost" from="@alice:localhost"><![CDATA[first follow-up]]></msg>\n'
            '<msg event_id="$a2:localhost" from="@alice:localhost"><![CDATA[more detail]]></msg>\n'
            "</queued_messages>",
        ),
        (["$b1:localhost"], "@bob:localhost", "extra context"),
        (["$a3:localhost"], "@alice:localhost", "reply to bob"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["caption", "bound", "in-flight-voice", "barrier"])
async def test_active_follow_up_backlog_holds_an_open_submission_after_idle(  # noqa: PLR0915 - drive four real queue paths
    monkeypatch: pytest.MonkeyPatch,
    *,
    ending: str,
) -> None:
    """Bob cannot split Alice's send or extend its hold; a voice received in time can finish preparing."""
    waits_for_voice = ending in {"in-flight-voice", "barrier"}
    hold = 0.1 if ending == "bound" else 10.0
    monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", hold)
    idle, busy_wait = asyncio.Event(), asyncio.Event()
    idle.set()

    async def wait_for_idle(_room: str, _thread: str | None) -> None:
        if not idle.is_set():
            busy_wait.set()
        await idle.wait()

    gate, batches = _recording_gate(0.0, wait_for_thread_response_idle=wait_for_idle)
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")
    lane_wait = AsyncMock(wraps=gate._wait_for_lane_slots)
    monkeypatch.setattr(gate, "_wait_for_lane_slots", lane_wait)
    alice_key = requester_coalescing_key(key.room_id, key.thread_id, "@user:localhost")
    upload, caption, bob = "$upload:localhost", "$caption:localhost", "$bob:localhost"
    release = asyncio.Event()
    bob_key = requester_coalescing_key(key.room_id, key.thread_id, "@bob:localhost")
    next_bob = "$next-bob:localhost"

    with capture_logs() as logs:
        opening = _image_pending(upload, 1_000_000, submission=_open())
        opening.event = replace(opening.event, active_follow_up=True)
        receipt = time.monotonic() - (hold + 1 if waits_for_voice else 0)
        await _admit_ready(gate, key, opening, receipt_time=receipt)
        await _admit_ready(
            gate,
            key,
            make_pending_event(
                _text_event(bob, "Bob's request", 1_000_010, sender="@bob:localhost", submission=_final()),
                opening.room,
                source_kind=MESSAGE_SOURCE_KIND,
                active_follow_up=True,
            ),
        )
        if waits_for_voice:
            lane = ReceiptLaneKey(key.room_id, "@user:localhost")
            slot = gate.enter_lane(lane, receipt_time=receipt + 0.01, submission_id="upload-1")
            voice = _voice_pending(caption, "look", 1_000_020, submission=_final())
            gate.submit_lane_slot(
                slot,
                key=alice_key,
                source_event_id=caption,
                ready_task=asyncio.create_task(_ready_after(release, voice)),
            )
        if ending == "barrier":
            await _admit_ready(gate, key, _pending(_text_event("$goal:localhost", "/goal status", 1_000_030)))
        try:
            if waits_for_voice:
                await _wait_for(lambda: lane_wait.called)
            else:
                await _wait_for(lambda: gate._gates[key].deadline == receipt + hold)
            assert not batches
            if ending == "caption":
                await _admit_ready(
                    gate,
                    bob_key,
                    _pending(_text_event(next_bob, "More from Bob", 1_000_015, sender="@bob:localhost")),
                )
                idle.clear()  # Another reply began while Alice's close was missing (it may be held on approval).
                await _admit_ready(
                    gate,
                    alice_key,
                    _pending(_text_event(caption, "look", 1_000_020, submission=_final())),
                )
                await asyncio.wait_for(busy_wait.wait(), timeout=0.5)
                assert not batches
        finally:
            release.set()
            idle.set()
        await _wait_for(lambda: len(batches) >= (3 if ending == "barrier" else 2))

    expected = (upload,) if ending == "bound" else (upload, caption)
    assert [
        (batch.handled_turn.source_event_ids, batch.facts.run_requester_id, batch.active_follow_up)
        for batch in batches[:2]
    ] == [
        (expected, "@user:localhost", True),
        ((bob, next_bob) if ending == "caption" else (bob,), "@bob:localhost", True),
    ]
    timeouts = [log for log in logs if log["event"] == "coalescing_gate_submission_timed_out"]
    assert len(timeouts) == (1 if ending == "bound" else 0)
    await gate.drain_all()


@pytest.mark.asyncio
async def test_open_submission_tail_arriving_during_post_timeout_idle_wait_gets_its_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After an idle wait, the original timeout may not expire a newly arrived part of the same send."""
    hold = 10.0
    monkeypatch.setattr(gate_module, "_SUBMISSION_WAIT_SECONDS", hold)
    waiting, idle = asyncio.Event(), asyncio.Event()
    calls = 0

    async def wait_for_idle(_room: str, _thread: str | None) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            waiting.set()
            await idle.wait()

    gate, batches = _recording_gate(0.0, wait_for_thread_response_idle=wait_for_idle)
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")
    first, extra, close = "$first:localhost", "$extra:localhost", "$close:localhost"
    await _admit_ready(
        gate,
        key,
        _image_pending(first, 1_000_000, submission=_open()),
        receipt_time=time.monotonic() - hold - 1,
    )
    try:
        await asyncio.wait_for(waiting.wait(), timeout=2)
        receipt = time.monotonic()
        await _admit_ready(gate, key, _image_pending(extra, 1_000_010, submission=_open()), receipt_time=receipt)
    finally:
        idle.set()
    await _wait_for(lambda: gate._gates[key].deadline == receipt + hold)
    assert not batches
    await _admit_ready(gate, key, _pending(_text_event(close, "Describe them", 1_000_020, submission=_final())))
    await gate.drain_all()
    assert [batch.handled_turn.source_event_ids for batch in batches] == [(first, extra, close)]


@pytest.mark.asyncio
async def test_active_follow_up_backlog_keeps_media_with_its_own_requester() -> None:
    """Another requester's queued media never joins a follow-up turn's payload."""
    calls: list[tuple[list[str], str, list[str]]] = []
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(
            (
                list(batch.handled_turn.source_event_ids),
                batch.facts.run_requester_id,
                [media_event.event_id for media_event in batch.media_events],
            ),
        )

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    for event, source_kind, requester_user_id in (
        (_text_event("$a1:localhost", "look at this", 1_000_000), MESSAGE_SOURCE_KIND, "@alice:localhost"),
        (_image_event("$b1:localhost", 1_000_001), IMAGE_SOURCE_KIND, "@bob:localhost"),
    ):
        await _admit_ready(
            gate,
            key,
            make_pending_event(
                event,
                room,
                source_kind=source_kind,
                requester_user_id=requester_user_id,
                active_follow_up=True,
            ),
        )
    await gate.drain_all()

    assert calls == [
        (["$a1:localhost"], "@alice:localhost", []),
        (["$b1:localhost"], "@bob:localhost", ["$b1:localhost"]),
    ]


@pytest.mark.asyncio
async def test_active_follow_up_backlog_keeps_a_message_for_another_participant_out_of_this_agents_turn() -> None:
    """A queued message addressed to someone else runs as its own turn, so it cannot make the agent skip one for it."""
    calls: list[list[str]] = []
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    for event_id, body, for_another_participant in (
        ("$a1:localhost", "also check X", False),
        ("$a2:localhost", "@bob what do you think?", True),
        ("$a3:localhost", "and Y", False),
    ):
        pending = make_pending_event(
            _text_event(event_id, body, 1_000_000),
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            requester_user_id="@alice:localhost",
            active_follow_up=True,
        )
        await _admit_ready(
            gate,
            key,
            replace(pending, event=replace(pending.event, for_another_participant=for_another_participant)),
        )
    # The message for someone else is another run, so a newer message of Alice's cannot supersede her earlier one.
    assert gate.queues_other_run(key, ("@alice:localhost", None))
    await gate.drain_all()

    assert calls == [["$a1:localhost"], ["$a2:localhost"], ["$a3:localhost"]]


@pytest.mark.parametrize(
    ("upload_mentions", "expected"),
    [
        (None, [["$img:localhost", "$caption:localhost"]]),
        (False, [["$img:localhost"], ["$caption:localhost"]]),
    ],
)
@pytest.mark.asyncio
async def test_an_upload_without_its_own_mention_stays_with_a_caption_for_another_participant(
    upload_mentions: bool | None,
    expected: list[list[str]],
) -> None:
    """An upload that mentions nobody leaves its addressing to its caption; one that mentions this agent does not."""
    calls: list[list[str]] = []
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    for event, source_kind, for_another_participant in (
        (_image_event("$img:localhost", 1_000_000), IMAGE_SOURCE_KIND, upload_mentions),
        (_text_event("$caption:localhost", "@bob look at this", 1_000_001), MESSAGE_SOURCE_KIND, True),
    ):
        pending = make_pending_event(
            event,
            room,
            source_kind=source_kind,
            requester_user_id="@alice:localhost",
            active_follow_up=True,
        )
        await _admit_ready(
            gate,
            key,
            replace(pending, event=replace(pending.event, for_another_participant=for_another_participant)),
        )
    await gate.drain_all()

    assert calls == expected


@pytest.mark.asyncio
async def test_an_upload_between_messages_for_different_participants_stays_with_the_caption_after_it() -> None:
    """An upload that mentions nobody goes with the message after it, not with an earlier message for another participant."""
    calls: list[list[str]] = []
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    for event, source_kind, for_another_participant in (
        (_text_event("$ask:localhost", "@mindroom check X", 1_000_000), MESSAGE_SOURCE_KIND, False),
        (_image_event("$img:localhost", 1_000_001), IMAGE_SOURCE_KIND, None),
        (_text_event("$caption:localhost", "@bob look at this", 1_000_002), MESSAGE_SOURCE_KIND, True),
    ):
        pending = make_pending_event(
            event,
            room,
            source_kind=source_kind,
            requester_user_id="@alice:localhost",
            active_follow_up=True,
        )
        await _admit_ready(
            gate,
            key,
            replace(pending, event=replace(pending.event, for_another_participant=for_another_participant)),
        )
    await gate.drain_all()

    assert calls == [["$ask:localhost"], ["$img:localhost", "$caption:localhost"]]


@pytest.mark.asyncio
async def test_active_follow_up_turn_carries_the_notices_of_follow_ups_still_queued_behind_it() -> None:
    """A follow-up batch hands dispatch the queued notices of the follow-ups its flush left queued, and nothing more."""
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    flushed: list[tuple[list[str], tuple[QueuedHumanNoticeReservation, ...]]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        flushed.append((list(batch.handled_turn.source_event_ids), batch.queued_follow_up_notices))

    gate = CoalescingGate(dispatch_turn=dispatch_batch, debounce_seconds=lambda: 0.0, is_shutting_down=lambda: False)
    notices: dict[str, QueuedHumanNoticeReservation] = {}
    for event_id, requester in (("$a1:localhost", "@alice:localhost"), ("$b1:localhost", "@bob:localhost")):
        pending = make_pending_event(
            _text_event(event_id, "more", 1_000_000),
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            requester_user_id=requester,
            active_follow_up=True,
        )
        pending.notice = notices[event_id] = MagicMock(spec=QueuedHumanNoticeReservation)
        await _admit_ready(gate, key, pending)
    await gate.drain_all()

    assert flushed == [(["$a1:localhost"], (notices["$b1:localhost"],)), (["$b1:localhost"], ())]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "addressing", "active_requester_id"),
    [
        pytest.param(MidTurnMode.QUEUE, None, "@bob:localhost", id="unmentioned-queue"),
        pytest.param(MidTurnMode.STEER, None, "@alice:localhost", id="explicit-steer"),
        pytest.param(MidTurnMode.AUTO, None, "@bob:localhost", id="judged-correction"),
        pytest.param(MidTurnMode.AUTO, True, "@bob:localhost", id="admitted-team-request"),
        pytest.param(MidTurnMode.AUTO, None, "@alice:localhost", id="active-requesters-auto"),
        pytest.param(MidTurnMode.AUTO, None, None, id="approval-hold-auto"),
    ],
)
async def test_held_follow_ups_keep_their_indicators_and_fifo_order_across_requesters(
    mode: MidTurnMode,
    addressing: bool | None,
    active_requester_id: str | None,
) -> None:
    """A handoff disarms still-queued follow-ups without clearing their live indicators."""
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    key = active_follow_up_coalescing_key(room.room_id, "$thread")
    target = MessageTarget.resolve(room.room_id, key.thread_id, "$active")
    alice, bob = "@alice:localhost", "@bob:localhost"
    lifecycle = ResponseLifecycleCoordinator()
    conversation = lifecycle._conversation_for(target)
    conversation.bind_active_requester(active_requester_id)
    lifecycle._hold_for_approval(PausedReply("principal", "approval", room.room_id, key.thread_id))
    during_bob: list[tuple[dict[str, str], ...]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        for notice in batch.queued_follow_up_notices:
            notice.disarm()
        for notice in batch.notices:
            notice.release()
        if batch.handled_turn.source_event_ids == ("$bob",):
            conversation.bind_active_requester(bob)
            assert conversation.pending_message_snapshot() == ()
            during_bob.append(snapshot())

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=lifecycle.wait_for_thread_idle,
    )
    snapshot = lifecycle.pending_mid_turn_callback(target)
    assert snapshot is not None
    for event_id, requester, send_mode, mentions in (
        ("$bob", bob, MidTurnMode.QUEUE, False),
        ("$alice", alice, mode, addressing),
        ("$later", alice, MidTurnMode.QUEUE, None),
    ):
        event = _text_event(event_id, "Update the report for May", 1_000_000)
        event.source["content"][MID_TURN_MODE_KEY] = send_mode.value
        envelope = request_envelope(target=target, reply_to_event_id=event_id, prompt=event.body, user_id=requester)
        notice = lifecycle.reserve_waiting_human_message(
            target=target,
            response_envelope=envelope,
            mentions_nobody=mentions is None,
            mode=send_mode,
        )
        assert notice is not None
        pending = make_pending_event(
            event,
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            requester_user_id=requester,
            notice=notice,
        )
        pending.event = replace(pending.event, for_another_participant=mentions)
        await _admit_ready(gate, key, pending)

    if active_requester_id is None:
        # Alice resumes the approval after both people queued messages; her requester was unbound on admission.
        conversation.bind_active_requester(alice)
    judge = None
    if mode is MidTurnMode.AUTO and addressing is None and active_requester_id == bob:
        judge = MidTurnGate(
            active_text="Update the report for April",
            evaluate=AsyncMock(return_value=False),
            on_stop=conversation.mark_stopped_reply,
        )
        conversation.mid_turn_gate = judge
        outcome = await judge.decide(conversation.interrupting_snapshot(), current=lambda: True)
        assert outcome is MidTurnOutcome.CANNOT_WAIT
    before_handoff = snapshot()
    if judge is not None:
        judge.report_stop()
    conversation.mid_turn_gate = None
    conversation.bind_active_requester(None)  # The active reply clears this before dispatch disarms notices.
    lifecycle._release_approval_hold("approval")
    await gate.drain_all()

    alice_queued = {"event_id": "$alice", "state": "queued"}
    later_queued = {"event_id": "$later", "state": "queued"}
    assert during_bob == [(alice_queued, later_queued)]
    assert before_handoff == (
        {"event_id": "$bob", "state": "queued"},
        {**alice_queued, "state": "steering" if judge is not None or mode is MidTurnMode.STEER else "queued"},
        later_queued,
    )
    assert snapshot() == ()


@pytest.mark.asyncio
async def test_requester_turn_carries_no_queued_follow_up_notices() -> None:
    """Only an active response's follow-up batch disarms notices of what still waits behind it."""
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@alice:localhost"))
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    flushed: list[tuple[QueuedHumanNoticeReservation, ...]] = []
    gate = CoalescingGate(
        dispatch_turn=AsyncMock(side_effect=lambda batch: flushed.append(batch.queued_follow_up_notices)),
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    for event_id, for_another_participant in (("$a1:localhost", False), ("$a2:localhost", True)):
        pending = make_pending_event(
            _text_event(event_id, "more", 1_000_000),
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            requester_user_id="@alice:localhost",
        )
        pending.event = replace(pending.event, for_another_participant=for_another_participant)
        pending.notice = MagicMock(spec=QueuedHumanNoticeReservation)
        await _admit_ready(gate, key, pending)
    await gate.drain_all()

    assert flushed == [(), ()]


@pytest.mark.asyncio
async def test_a_flushed_turn_sees_a_run_queued_after_its_flush() -> None:
    """Dispatch asks whether another run waits after awaiting its context, so the turn's answer stays live."""
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    answers: list[tuple[bool, bool]] = []
    gate: CoalescingGate

    def follow_up(event_id: str, requester: str) -> PendingEvent:
        return make_pending_event(
            _text_event(event_id, "more", 1_000_000),
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            requester_user_id=requester,
            active_follow_up=True,
        )

    async def dispatch_batch(batch: PreparedTurn) -> None:
        if batch.handled_turn.source_event_ids != ("$a1:localhost",):
            return
        before = batch.queues_other_run(("@alice:localhost", None))
        await _admit_ready(gate, key, follow_up("$b1:localhost", "@bob:localhost"))
        answers.append((before, batch.queues_other_run(("@alice:localhost", None))))

    gate = CoalescingGate(dispatch_turn=dispatch_batch, debounce_seconds=lambda: 0.0, is_shutting_down=lambda: False)
    await _admit_ready(gate, key, follow_up("$a1:localhost", "@alice:localhost"))
    await gate.drain_all()

    assert answers == [(False, True)]


@pytest.mark.asyncio
async def test_a_queued_follow_up_from_the_same_speaker_is_the_same_run() -> None:
    """A speaker who writes for a requester, as in a contact room, queues the same run only for that speaker.

    Every sender in a contact room runs as the agent's owner, so the speaker is what tells one side's follow-up,
    which may supersede that side's older message, from the other side's message, which may not.
    """
    gate = CoalescingGate(
        dispatch_turn=AsyncMock(),
        debounce_seconds=lambda: 60.0,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@alice:localhost"))
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    pending = make_pending_event(
        _text_event("$later:localhost", "Actually Saturday?", 1_000_000),
        room,
        source_kind=MESSAGE_SOURCE_KIND,
        facts=make_ingress_facts(
            "@bob:localhost",
            requester_user_id="@alice:localhost",
            acting_requester_id="@alice:localhost",
        ),
    )
    assert pending.facts.run_identity == ("@alice:localhost", "@bob:localhost")
    await _admit_ready(gate, key, pending)
    assert not gate.queues_other_run(key, ("@alice:localhost", "@bob:localhost"))
    assert gate.queues_other_run(key, ("@alice:localhost", None))
    assert gate.queues_other_run(key, ("@alice:localhost", "@carol:localhost"))
    await gate.drain_all()


@pytest.mark.asyncio
async def test_a_queued_message_for_another_participant_is_another_run_in_any_queue() -> None:
    """Outside a busy conversation too, a queued message for someone else keeps a newer one from superseding this turn.

    An edit can readdress the message while it waits, after the turn being
    dispatched read its history, so only the queue knows.
    """
    gate = CoalescingGate(
        dispatch_turn=AsyncMock(),
        debounce_seconds=lambda: 60.0,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    pending = make_pending_event(
        _text_event("$later:localhost", "what do you think?", 1_000_000),
        room,
        source_kind=MESSAGE_SOURCE_KIND,
        requester_user_id="@user:localhost",
    )
    await _admit_ready(gate, key, pending)
    assert not gate.queues_other_run(key, ("@user:localhost", None))

    assert gate.apply_pending_edit(
        room_id="!room:localhost",
        source_event_id="$later:localhost",
        sender="@user:localhost",
        body="@bob what do you think?",
        new_content={"msgtype": "m.text", "body": "@bob what do you think?"},
        for_another_participant=True,
    )
    assert gate.queues_other_run(key, ("@user:localhost", None))
    await gate.drain_all()


@pytest.mark.asyncio
async def test_an_edit_that_addresses_another_participant_takes_its_queued_message_out_of_this_agents_turn() -> None:
    """A queued message edited to mention someone else is batched by its edited addressing."""
    calls: list[list[str]] = []
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 60.0,
        is_shutting_down=lambda: False,
    )
    for event_id, body in (("$a1:localhost", "also check X"), ("$a2:localhost", "and Y")):
        await _admit_ready(
            gate,
            key,
            make_pending_event(
                _text_event(event_id, body, 1_000_000),
                room,
                source_kind=MESSAGE_SOURCE_KIND,
                requester_user_id="@user:localhost",
                active_follow_up=True,
            ),
        )
    assert gate.apply_pending_edit(
        room_id="!room:localhost",
        source_event_id="$a2:localhost",
        sender="@user:localhost",
        body="@bob and Y?",
        new_content={"msgtype": "m.text", "body": "@bob and Y?"},
        for_another_participant=True,
    )
    await gate.drain_all()

    assert calls == [["$a1:localhost"], ["$a2:localhost"]]


@pytest.mark.asyncio
async def test_media_tailed_follow_up_backlog_flushes_immediately_at_idle() -> None:
    """A follow-up backlog ending in unmarked media flushes at idle without a debounce wait."""
    calls: list[list[str]] = []
    idle = asyncio.Event()
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    async def wait_for_thread_response_idle(room_id: str, thread_id: str | None) -> None:
        if (room_id, thread_id) == (key.room_id, key.thread_id):
            await idle.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 60.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_for_thread_response_idle,
    )

    await _admit_ready(
        gate,
        key,
        make_pending_event(
            _image_event("$img:localhost", 1_000_000),
            nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
            source_kind=IMAGE_SOURCE_KIND,
            requester_user_id="@user:localhost",
            active_follow_up=True,
        ),
    )
    await asyncio.sleep(0.01)
    assert calls == []

    idle.set()
    await _wait_for(lambda: calls == [["$img:localhost"]])
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_different_thread_normal_gate_does_not_wait_behind_older_active_backlog() -> None:
    """Other-thread work must dispatch while this target's active backlog still waits."""
    batches: list[list[str]] = []
    active_wait_started = asyncio.Event()
    release_active_wait = asyncio.Event()
    active_key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")
    normal_key = CoalescingKey("!room:localhost", "$other-thread:localhost", RequesterCoalescingOwner("@bob:localhost"))

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(list(batch.handled_turn.source_event_ids))

    async def wait_for_thread_response_idle(room_id: str, thread_id: str | None) -> None:
        if (room_id, thread_id) == (active_key.room_id, active_key.thread_id):
            active_wait_started.set()
            await release_active_wait.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_for_thread_response_idle,
    )

    await _admit_ready(
        gate,
        active_key,
        make_pending_event(
            _text_event("$active:localhost", "queued while active", 1_000_000),
            nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
            source_kind=MESSAGE_SOURCE_KIND,
            requester_user_id="@alice:localhost",
            active_follow_up=True,
        ),
    )
    await active_wait_started.wait()

    slot = gate.enter_lane(
        ReceiptLaneKey(room_id=normal_key.room_id, sender_id=normal_key.owner.requester_user_id),
    )
    gate.submit_lane_slot(
        slot,
        key=normal_key,
        source_event_id="$normal:localhost",
        ready_result=ReadyPendingEvent(
            pending_event=_pending(_text_event("$normal:localhost", "later normal", 1_000_001)),
        ),
    )
    await _wait_for(lambda: batches == [["$normal:localhost"]])

    release_active_wait.set()
    await gate.drain_all()

    assert batches == [["$normal:localhost"], ["$active:localhost"]]


@pytest.mark.asyncio
async def test_unready_lane_slot_backlog_combines_into_one_turn() -> None:
    """Text queued behind an unready lane slot dispatches as one combined turn on release."""
    batches: list[PreparedTurn] = []
    release_first = asyncio.Event()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.02,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    first_pending = _pending(_text_event("$first:localhost", "first", 1_000_000))
    first_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    gate.submit_lane_slot(
        first_slot,
        key=key,
        source_event_id="$first:localhost",
        ready_task=asyncio.create_task(_ready_after(release_first, first_pending)),
    )

    await asyncio.sleep(0.05)
    second_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    gate.submit_lane_slot(
        second_slot,
        key=key,
        source_event_id="$second:localhost",
        ready_result=ReadyPendingEvent(pending_event=_pending(_text_event("$second:localhost", "second", 1_000_001))),
    )
    await asyncio.sleep(0.05)
    third_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    gate.submit_lane_slot(
        third_slot,
        key=key,
        source_event_id="$third:localhost",
        ready_result=ReadyPendingEvent(pending_event=_pending(_text_event("$third:localhost", "third", 1_000_002))),
    )
    await asyncio.sleep(0.05)

    assert batches == []

    release_first.set()
    await _wait_for(lambda: len(batches) >= 1)

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$first:localhost", "$second:localhost", "$third:localhost"],
    ]


@pytest.mark.asyncio
async def test_voice_readiness_delay_combines_backlog_in_receipt_order() -> None:
    """A slow STT result holds later text in the lane window, then both flush as one turn."""
    gate, batches = _recording_gate(0.03)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    voice_ready = asyncio.Event()

    voice_pending = _voice_pending("$voice:localhost", "voice transcript", 1_000_000)
    voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    gate.submit_lane_slot(
        voice_slot,
        key=key,
        source_event_id="$voice:localhost",
        ready_task=asyncio.create_task(_ready_after(voice_ready, voice_pending)),
    )
    await asyncio.sleep(0.08)
    await _admit_ready(gate, key, _pending(_text_event("$typed:localhost", "typed follow-up", 1_000_800)))

    assert batches == []

    voice_ready.set()
    await _wait_for(
        lambda: (
            [list(batch.handled_turn.source_event_ids) for batch in batches]
            == [["$voice:localhost", "$typed:localhost"]]
        ),
    )


@pytest.mark.asyncio
async def test_failed_lane_ready_task_does_not_block_later_lane_work() -> None:
    """A raising ready task settles its slot so later same-lane work still dispatches."""
    batches: list[PreparedTurn] = []
    fail_voice = asyncio.Event()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    async def failed_voice() -> ReadyPendingEvent:
        await fail_voice.wait()
        msg = "voice failed"
        raise RuntimeError(msg)

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    gate.submit_lane_slot(
        voice_slot,
        key=key,
        source_event_id="$voice:localhost",
        ready_task=asyncio.create_task(failed_voice()),
    )
    later_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    gate.submit_lane_slot(
        later_slot,
        key=key,
        source_event_id="$later:localhost",
        ready_result=ReadyPendingEvent(pending_event=_pending(_text_event("$later:localhost", "later", 1_000_002))),
    )
    fail_voice.set()

    await _wait_for(lambda: [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$later:localhost"]])
    assert voice_slot.settled.is_set()


@pytest.mark.asyncio
async def test_lane_admission_does_not_wait_for_its_own_unsettled_slot() -> None:
    """A lane-admitted event is already ready and must not wait for its own slot to settle."""
    gate, batches = _recording_gate(0.0)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    ready = ReadyPendingEvent(
        pending_event=_pending(_text_event("$lane:localhost", "lane text", 1_000_002)),
    )
    delivery = LaneDelivery(
        key=key,
        source_event_id="$lane:localhost",
        ready_result=ready,
        ready_task=None,
        received_at=1_000.0,
    )

    try:
        await gate._admit_from_lane(slot, delivery, ready)
        await _wait_for(
            lambda: [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$lane:localhost"]],
        )
        assert not slot.settled.is_set()
    finally:
        gate.release_lane_slot(slot)
        await gate.drain_all()


@pytest.mark.asyncio
async def test_bounded_shutdown_marks_internal_drain_failure_incomplete() -> None:
    """Unexpected drain failures during shutdown must make checkpointing unsafe."""
    gate = CoalescingGate(
        dispatch_turn=AsyncMock(),
        debounce_seconds=lambda: 60.0,
        is_shutting_down=lambda: True,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    await _admit_ready(gate, key, _pending(_text_event("$text:localhost", "typed", 1_000_000)))

    async def fail_dispatch_claim(
        _key: CoalescingKey,
        _gate: object,
        _admissions: object,
    ) -> None:
        msg = "internal drain failed"
        raise RuntimeError(msg)

    gate._dispatch_claim = fail_dispatch_claim

    result = await gate.drain_all(ready_timeout_seconds=0.01)

    assert result.completed is False
    assert result.dispatch_failure_count == 1


@pytest.mark.asyncio
async def test_bounded_shutdown_times_out_stuck_in_flight_dispatch() -> None:
    """Bounded shutdown must return unsafe instead of hanging on a stuck dispatch."""
    dispatch_started = asyncio.Event()
    release_dispatch = asyncio.Event()
    cancelled_args: list[tuple[object, ...]] = []

    async def dispatch_batch(_batch: PreparedTurn) -> None:
        dispatch_started.set()
        try:
            await release_dispatch.wait()
        except asyncio.CancelledError as exc:
            cancelled_args.append(exc.args)
            raise

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: True,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    await _admit_ready(gate, key, _pending(_text_event("$text:localhost", "typed", 1_000_000)))
    await asyncio.wait_for(dispatch_started.wait(), timeout=0.5)

    drain_task = asyncio.create_task(gate.drain_all(ready_timeout_seconds=0.01))
    try:
        result = await asyncio.wait_for(asyncio.shield(drain_task), timeout=0.2)
    except TimeoutError:  # pragma: no cover - documents the failure mode on regression
        pytest.fail("bounded drain hung behind in-flight dispatch")
    finally:
        release_dispatch.set()
        if not drain_task.done():
            drain_task.cancel()
            await asyncio.gather(drain_task, return_exceptions=True)

    assert result.completed is False
    assert result.dispatch_cancelled_count == 1
    assert cancelled_args == [()]


@pytest.mark.asyncio
async def test_bounded_shutdown_preserves_shutdown_intent_for_drain_tasks() -> None:
    """Bounded sync-restart drains should preserve restart provenance for in-flight dispatch."""
    dispatch_started = asyncio.Event()
    release_dispatch = asyncio.Event()
    cancelled_args: list[tuple[object, ...]] = []

    async def dispatch_batch(_batch: PreparedTurn) -> None:
        dispatch_started.set()
        try:
            await release_dispatch.wait()
        except asyncio.CancelledError as exc:
            cancelled_args.append(exc.args)
            raise

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: True,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    await _admit_ready(gate, key, _pending(_text_event("$text:localhost", "typed", 1_000_000)))
    await asyncio.wait_for(dispatch_started.wait(), timeout=0.5)

    drain_task = asyncio.create_task(
        gate.drain_all(
            ready_timeout_seconds=0.01,
            shutdown_intent=SYNC_RESTART_SHUTDOWN,
        ),
    )
    try:
        result = await asyncio.wait_for(asyncio.shield(drain_task), timeout=0.2)
    except TimeoutError:  # pragma: no cover - documents the failure mode on regression
        pytest.fail("bounded drain hung behind in-flight dispatch")
    finally:
        release_dispatch.set()
        if not drain_task.done():
            drain_task.cancel()
            await asyncio.gather(drain_task, return_exceptions=True)

    assert result.completed is False
    assert result.dispatch_cancelled_count == 1
    assert cancelled_args == [(_SYNC_RESTART_CANCEL_MSG,)]


@pytest.mark.asyncio
async def test_bounded_drain_does_not_wait_forever_on_external_dispatch_gate() -> None:
    """A bounded drain must not wait indefinitely for an active-follow-up idle gate."""
    calls: list[list[str]] = []
    dispatch_wait_started = asyncio.Event()
    release_dispatch_wait = asyncio.Event()
    key = active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")

    async def wait_for_thread_response_idle(room_id: str, thread_id: str | None) -> None:
        if (room_id, thread_id) == (key.room_id, key.thread_id):
            dispatch_wait_started.set()
            await release_dispatch_wait.wait()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        calls.append(list(batch.handled_turn.source_event_ids))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_for_thread_response_idle,
    )
    await _admit_ready(
        gate,
        key,
        make_pending_event(
            _text_event("$text:localhost", "typed", 1_000_000),
            nio.MatrixRoom("!room:localhost", "@mindroom:localhost"),
            source_kind=MESSAGE_SOURCE_KIND,
            requester_user_id="@user:localhost",
            active_follow_up=True,
        ),
    )
    await dispatch_wait_started.wait()

    drain_task = asyncio.create_task(gate.drain_all(ready_timeout_seconds=0.01))
    try:
        result = await asyncio.wait_for(asyncio.shield(drain_task), timeout=0.2)
    except TimeoutError:  # pragma: no cover - documents the failure mode on regression
        pytest.fail("bounded drain hung behind external dispatch gate")
    finally:
        release_dispatch_wait.set()
        if not drain_task.done():
            drain_task.cancel()
            await asyncio.gather(drain_task, return_exceptions=True)

    assert result.completed is True
    assert calls == [["$text:localhost"]]


@pytest.mark.asyncio
async def test_bounded_shutdown_closes_metadata_for_abandoned_ready_work() -> None:
    """Gate-owned events must close before bounded shutdown discards failed queued work."""
    claim = live_turn_claim("$text:localhost")
    gate = CoalescingGate(
        dispatch_turn=AsyncMock(),
        debounce_seconds=lambda: 60.0,
        is_shutting_down=lambda: True,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    pending = _pending(_text_event("$text:localhost", "typed", 1_000_000))
    pending.claim = claim
    await gate.admit(key, ready_result=ReadyPendingEvent(pending_event=pending))

    async def fail_dispatch_claim(
        _key: CoalescingKey,
        _gate: object,
        _admissions: object,
    ) -> None:
        msg = "internal drain failed"
        raise RuntimeError(msg)

    gate._dispatch_claim = fail_dispatch_claim

    result = await gate.drain_all(ready_timeout_seconds=0.01)

    assert result.completed is False
    assert result.dispatch_failure_count == 1
    assert result.dropped_ready_count == 1
    assert not turn_claim_is_live(claim)
    assert gate._gates == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("ready_timeout_seconds", [None, 0.0, 0.1])
async def test_drain_all_waits_for_cancelled_root_claim_cleanup(ready_timeout_seconds: float | None) -> None:
    """A root dispatch cancelled before starting releases its claim in its done callback."""
    gate, batches = _recording_gate(0.0)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))
    claim = live_turn_claim("$root:localhost")
    pending = _pending(_text_event("$root:localhost", "typed", 1_000_000))
    pending.claim = claim
    await _admit_ready(gate, key, pending)

    entry = gate._gates[key]
    gate._start_root_dispatch(key, entry, gate._claim_front_events(entry, 1))
    (root_task,) = gate._root_dispatches
    root_task.cancel()
    await asyncio.sleep(0)  # Let cancellation finish, but run before the queued done callback.
    assert root_task.cancelled()
    assert turn_claim_is_live(claim)

    assert (await gate.drain_all(ready_timeout_seconds=ready_timeout_seconds)).completed
    assert not turn_claim_is_live(claim)
    assert not gate.has_pending_source_event("$root:localhost")
    assert not batches


@pytest.mark.asyncio
async def test_drain_all_waits_for_lane_slot_to_admit() -> None:
    """Unbounded drains must treat undelivered lane slots as pending ingress work."""
    batches: list[PreparedTurn] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: True,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))

    drain_task = asyncio.create_task(gate.drain_all())
    await _wait_for(lambda: gate._active_drain_context is not None and not drain_task.done())
    assert drain_task.done() is False
    assert slot.released is False

    gate.submit_lane_slot(
        slot,
        key=key,
        source_event_id="$voice:localhost",
        ready_result=ReadyPendingEvent(
            pending_event=_voice_pending("$voice:localhost", "voice transcript", 1_000_000),
        ),
    )
    await asyncio.wait_for(drain_task, timeout=10.0)

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$voice:localhost"]]


@pytest.mark.asyncio
async def test_debounce_does_not_wait_for_later_lane_slot_outside_window() -> None:
    """A slot entered after the quiet window should not delay the already-ready prompt."""
    gate, batches = _recording_gate(0.01)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, key, _pending(_text_event("$text:localhost", "typed first", 1_000_000)))
    await asyncio.sleep(0.03)
    slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    await asyncio.sleep(0.01)

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$text:localhost"]]

    gate.submit_lane_slot(
        slot,
        key=key,
        source_event_id="$voice:localhost",
        ready_result=ReadyPendingEvent(pending_event=_voice_pending("$voice:localhost", "voice later", 1_000_050)),
    )
    await gate.drain_all()

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$text:localhost"],
        ["$voice:localhost"],
    ]


@pytest.mark.asyncio
async def test_ready_text_waits_behind_unready_older_voice_lane_slot() -> None:
    """Ready text behind an unready voice slot must not deliver until the voice resolves."""
    batches: list[PreparedTurn] = []
    release_voice = asyncio.Event()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    voice_pending = _voice_pending("$voice:localhost", "voice first", 1_000_000)
    voice_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    gate.submit_lane_slot(
        voice_slot,
        key=key,
        source_event_id="$voice:localhost",
        ready_task=asyncio.create_task(_ready_after(release_voice, voice_pending)),
    )
    text_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    gate.submit_lane_slot(
        text_slot,
        key=key,
        source_event_id="$text:localhost",
        ready_result=ReadyPendingEvent(pending_event=_pending(_text_event("$text:localhost", "text", 1_000_002))),
    )

    await asyncio.sleep(0.01)
    assert batches == []
    assert _coalescing_gate_is_idle(gate)
    assert not text_slot.settled.is_set()

    release_voice.set()
    await gate.drain_all()

    dispatched_ids = [event_id for batch in batches for event_id in batch.handled_turn.source_event_ids]
    assert dispatched_ids == ["$voice:localhost", "$text:localhost"]


@pytest.mark.asyncio
async def test_different_canonical_threads_do_not_serialize_after_admission() -> None:
    """Same-owner canonical thread gates should dispatch independently after admission."""
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    batches: list[list[str]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(list(batch.handled_turn.source_event_ids))
        if batch.coalescing_key.thread_id == "$thread-a:localhost":
            first_started.set()
            await release_first.wait()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    first_key = CoalescingKey("!room:localhost", "$thread-a:localhost", RequesterCoalescingOwner("@user:localhost"))
    second_key = CoalescingKey("!room:localhost", "$thread-b:localhost", RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, first_key, _pending(_text_event("$first:localhost", "first", 1_000_000)))
    await _wait_for(first_started.is_set)
    await _admit_ready(gate, second_key, _pending(_text_event("$second:localhost", "second", 1_000_001)))

    await _wait_for(
        lambda: [ids for ids in batches if ids == ["$second:localhost"]] == [["$second:localhost"]],
    )
    release_first.set()
    await gate.drain_all()

    assert batches == [["$first:localhost"], ["$second:localhost"]]


@pytest.mark.asyncio
async def test_none_resolving_lane_slot_settles_without_residue() -> None:
    """A ready task resolving to None settles its slot so later same-lane work dispatches."""
    batches: list[PreparedTurn] = []
    release_none = asyncio.Event()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    none_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    gate.submit_lane_slot(
        none_slot,
        key=key,
        source_event_id="$none:localhost",
        ready_task=asyncio.create_task(_none_after(release_none)),
    )
    later_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    gate.submit_lane_slot(
        later_slot,
        key=key,
        source_event_id="$later:localhost",
        ready_result=ReadyPendingEvent(pending_event=_pending(_text_event("$later:localhost", "later", 1_000_001))),
    )

    release_none.set()
    await gate.drain_all()

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$later:localhost"]]
    assert none_slot.settled.is_set()
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_recovery_context_survives_existing_lane_and_gate_workers() -> None:
    """Durable recovery intent must reach dispatch workers created outside its context."""
    observed_recovery: list[bool] = []

    async def dispatch_batch(_batch: PreparedTurn) -> None:
        observed_recovery.append(turn_dispatch_recovery_active())

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    await asyncio.sleep(0)

    with turn_dispatch_recovery_scope(active=True):
        pending = _pending(_text_event("$recovered:localhost", "retry", 1_000_000))
        pending.event = replace(pending.event, turn_dispatch_recovery=turn_dispatch_recovery_active())
        gate.submit_lane_slot(
            slot,
            key=key,
            source_event_id=pending.event.event_id,
            ready_result=ReadyPendingEvent(pending_event=pending),
        )

    await gate.drain_all()

    assert observed_recovery == [True]


@pytest.mark.asyncio
async def test_partial_ready_failure_dispatches_ready_events_and_clears_claim() -> None:
    """One failing member of a same-window burst is skipped while survivors dispatch."""
    batches: list[PreparedTurn] = []
    release_none = asyncio.Event()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.02,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    ready_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    gate.submit_lane_slot(
        ready_slot,
        key=key,
        source_event_id="$ready:localhost",
        ready_result=ReadyPendingEvent(pending_event=_pending(_text_event("$ready:localhost", "ready", 1_000_000))),
    )
    none_slot = gate.enter_lane(ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id))
    gate.submit_lane_slot(
        none_slot,
        key=key,
        source_event_id="$none:localhost",
        ready_task=asyncio.create_task(_none_after(release_none)),
    )

    await asyncio.sleep(0.05)
    assert batches == []

    release_none.set()
    await gate.drain_all()

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$ready:localhost"]]
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
async def test_same_window_lane_slot_resolving_to_different_thread_waits_then_splits() -> None:
    """An in-window unready same-sender slot holds debounce, then dispatches under its resolved key."""
    batches: list[tuple[CoalescingKey, list[str]]] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append((batch.coalescing_key, list(batch.handled_turn.source_event_ids)))

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.03,
        is_shutting_down=lambda: False,
    )
    first_key = CoalescingKey("!room:localhost", "$thread-a:localhost", RequesterCoalescingOwner("@user:localhost"))
    second_key = CoalescingKey("!room:localhost", "$thread-b:localhost", RequesterCoalescingOwner("@user:localhost"))

    receipt_time = time.monotonic()
    await _admit_ready(gate, first_key, _image_pending("$first:localhost", 1_000_000), receipt_time=receipt_time)
    # The slot is received 5 ms into the window and entered before the drain runs, however late the loop resumes.
    slot = gate.enter_lane(
        ReceiptLaneKey(room_id=first_key.room_id, sender_id=first_key.owner.requester_user_id),
        receipt_time=receipt_time + 0.005,
    )
    await asyncio.sleep(0.05)

    assert batches == []

    gate.submit_lane_slot(
        slot,
        key=second_key,
        source_event_id="$second:localhost",
        ready_result=ReadyPendingEvent(
            pending_event=_pending(_text_event("$second:localhost", "second", 1_000_010)),
        ),
    )
    await gate.drain_all()

    assert sorted(batches) == sorted(
        [
            (first_key, ["$first:localhost"]),
            (second_key, ["$second:localhost"]),
        ],
    )


@pytest.mark.asyncio
async def test_batch_order_follows_lane_receipt_order_not_readiness_order() -> None:
    """One coalesced batch must keep lane receipt order even when readiness completes in reverse."""
    batches: list[PreparedTurn] = []
    release_first = asyncio.Event()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.5,
        is_shutting_down=lambda: False,
    )
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    first_pending = _pending(_text_event("$first:localhost", "first", 1_000_000))
    first_slot = gate.enter_lane(
        ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id),
        receipt_time=1.0,
    )
    second_slot = gate.enter_lane(
        ReceiptLaneKey(room_id=key.room_id, sender_id=key.owner.requester_user_id),
        receipt_time=1.2,
    )

    gate.submit_lane_slot(
        first_slot,
        key=key,
        source_event_id="$first:localhost",
        ready_task=asyncio.create_task(_ready_after(release_first, first_pending)),
    )
    gate.submit_lane_slot(
        second_slot,
        key=key,
        source_event_id="$second:localhost",
        ready_result=ReadyPendingEvent(pending_event=_pending(_text_event("$second:localhost", "second", 1_000_200))),
    )
    release_first.set()

    await gate.drain_all()

    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [
        ["$first:localhost", "$second:localhost"],
    ]


@pytest.mark.asyncio
async def test_messages_in_different_rooms_do_not_coalesce() -> None:
    """Same-user messages in different rooms stay independent batches."""
    gate, batches = _recording_gate(1.0)
    first_key = CoalescingKey("!room-a:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    second_key = CoalescingKey("!room-b:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, first_key, _pending(_text_event("$a:localhost", "room a", 1_000_000)))
    await _admit_ready(gate, second_key, _pending(_text_event("$b:localhost", "room b", 1_000_100)))

    await gate.drain_all()

    assert sorted(list(batch.handled_turn.source_event_ids) for batch in batches) == [
        ["$a:localhost"],
        ["$b:localhost"],
    ]


@pytest.mark.asyncio
async def test_messages_in_different_threads_do_not_coalesce() -> None:
    """Same-room messages in different threads stay independent batches."""
    gate, batches = _recording_gate(1.0)
    first_key = CoalescingKey("!room:localhost", "$thread-a:localhost", RequesterCoalescingOwner("@user:localhost"))
    second_key = CoalescingKey("!room:localhost", "$thread-b:localhost", RequesterCoalescingOwner("@user:localhost"))

    await _admit_ready(gate, first_key, _pending(_text_event("$a:localhost", "thread a", 1_000_000)))
    await _admit_ready(gate, second_key, _pending(_text_event("$b:localhost", "thread b", 1_000_100)))

    await gate.drain_all()

    assert sorted(list(batch.handled_turn.source_event_ids) for batch in batches) == [
        ["$a:localhost"],
        ["$b:localhost"],
    ]


@pytest.mark.asyncio
async def test_drain_all_flushes_pending_debounced_work_and_idles_gate() -> None:
    """Shutdown drain dispatches queued work without waiting out the debounce window."""
    gate, batches = _recording_gate(60.0)
    key = CoalescingKey("!room:localhost", "$thread:localhost", RequesterCoalescingOwner("@user:localhost"))
    await _admit_ready(gate, key, _pending(_text_event("$pending:localhost", "pending", 1_000_000)))
    assert batches == []

    result = await gate.drain_all()

    assert result.completed is True
    assert [list(batch.handled_turn.source_event_ids) for batch in batches] == [["$pending:localhost"]]
    assert _coalescing_gate_is_idle(gate)


@pytest.mark.asyncio
@pytest.mark.parametrize("mention", [False, True])
async def test_adaptive_text_burst_waits_and_mention_flushes(mention: bool) -> None:
    """Opted-in text coalesces; an ordinary explicit turn ends its pause."""
    batches: list[PreparedTurn] = []

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)

    gate = CoalescingGate(dispatch_turn=dispatch_batch, debounce_seconds=lambda: 0, is_shutting_down=lambda: False)
    key = requester_coalescing_key("!room:localhost", "$thread:localhost", "@user:localhost")
    first = _pending(_text_event("$first:localhost", "first", 1_000_000))
    first.text_debounce_seconds = 0.1
    await _admit_ready(gate, key, first)
    await asyncio.sleep(0.02)
    assert batches == []
    second = _pending(_text_event("$second:localhost", "@helper help" if mention else "second", 1_000_100))
    second.text_debounce_seconds = 0 if mention else 0.1
    await _admit_ready(gate, key, second)
    if not mention:
        await asyncio.sleep(0.02)
        assert batches == []
    await _wait_for(lambda: bool(batches), deadline_seconds=0.05 if mention else 0.3)
    assert len(batches) == 1
    assert batches[0].handled_turn.source_event_ids == ("$first:localhost", "$second:localhost")
    await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("backlog", [False, True])
@pytest.mark.parametrize(
    ("delays", "immediate_ids"),
    [
        ([0, 60], ("$0:localhost",)),
        ([60, 0, 60], ("$0:localhost", "$1:localhost")),
        ([0, 0, 60], ("$0:localhost", "$1:localhost")),
        ([None, 0.1], ("$0:localhost", "$1:localhost")),
    ],
)
async def test_later_adaptive_text_cannot_delay_an_immediate_prefix(
    delays: list[float | None],
    immediate_ids: tuple[str, ...],
    backlog: bool,
) -> None:
    """Only immediate text establishes a live prefix, not a completed media-only send."""
    batches: list[tuple[str, ...]] = []
    dispatched = asyncio.Event()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch.handled_turn.source_event_ids)
        dispatched.set()

    gate = CoalescingGate(dispatch_turn=dispatch_batch, debounce_seconds=lambda: 0, is_shutting_down=lambda: False)
    key = (
        active_follow_up_coalescing_key("!room:localhost", "$thread:localhost")
        if backlog
        else requester_coalescing_key("!room:localhost", "$thread:localhost", "@user:localhost")
    )
    event_ids = tuple(f"${index}:localhost" for index in range(len(delays)))
    try:
        # All admissions precede the drain's first chance to select a window.
        for event_id, delay in zip(event_ids, delays, strict=True):
            if delay is None:
                pending = _image_pending(event_id, 1_000_000, submission={"id": "photo", "more": False})
            else:
                pending = _pending(_text_event(event_id, "message", 1_000_000))
                pending.text_debounce_seconds = delay
            await _admit_ready(gate, key, pending)

        await asyncio.wait_for(dispatched.wait(), timeout=1)
        assert batches == [event_ids if backlog else immediate_ids]
    finally:
        await gate.drain_all()

    remaining = event_ids[len(immediate_ids) :]
    assert batches == ([event_ids] if backlog or not remaining else [immediate_ids, remaining])


@pytest.mark.asyncio
async def test_an_edit_of_a_queued_message_changes_what_its_turn_answers() -> None:
    """An edit that arrives before the message's turn starts replaces the text the turn answers."""
    gate, dispatched = _recording_gate(60.0)
    key = CoalescingKey("!room:localhost", None, RequesterCoalescingOwner("@user:localhost"))
    original = _text_event("$queued:localhost", "what is 2+2?", 1_000_000)
    original.source["content"]["m.relates_to"] = {"rel_type": "m.thread", "event_id": "$root:localhost"}
    await _admit_ready(gate, key, _pending(original))
    edited = {"msgtype": "m.text", "body": "what is 3+3?"}

    assert not gate.apply_pending_edit(
        room_id="!room:localhost",
        source_event_id="$queued:localhost",
        sender="@someone-else:localhost",
        body="what is 3+3?",
        new_content=edited,
        for_another_participant=None,
    )
    assert gate.apply_pending_edit(
        room_id="!room:localhost",
        source_event_id="$queued:localhost",
        sender="@user:localhost",
        body="what is 3+3?",
        new_content=edited,
        for_another_participant=None,
    )
    await gate.drain_all()

    (batch,) = dispatched
    assert batch.event.body == "what is 3+3?"
    assert batch.handled_turn.source_event_prompts == {"$queued:localhost": "what is 3+3?"}
    assert batch.event.source["content"]["m.relates_to"] == {"rel_type": "m.thread", "event_id": "$root:localhost"}
    assert not gate.apply_pending_edit(
        room_id="!room:localhost",
        source_event_id="$queued:localhost",
        sender="@user:localhost",
        body="too late",
        new_content={"msgtype": "m.text", "body": "too late"},
        for_another_participant=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("original_mode", "raw_audio", "expected_mode"),
    [(None, False, MidTurnMode.STEER), ("queue", False, MidTurnMode.QUEUE), ("steer", True, MidTurnMode.STEER)],
)
@pytest.mark.parametrize("edited_mode", [None, "steer"])
async def test_an_edit_of_a_queued_message_keeps_its_original_mid_turn_mode(
    original_mode: str | None,
    raw_audio: bool,
    expected_mode: MidTurnMode,
    edited_mode: str | None,
) -> None:
    """A queued message answers with the mode it was sent with; an edit's mode key, or its lack, changes nothing."""
    dispatch = AsyncMock()
    gate = CoalescingGate(dispatch_turn=dispatch, debounce_seconds=lambda: 60.0, is_shutting_down=lambda: False)
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    key = requester_coalescing_key(room.room_id, None, "@user:localhost")
    original = _text_event("$queued:localhost", "what is 2+2?", 1_774_019_700_000)
    source_kind = VOICE_SOURCE_KIND if raw_audio else MESSAGE_SOURCE_KIND
    if raw_audio:
        original.source["content"][VOICE_RAW_AUDIO_FALLBACK_KEY] = True
    if original_mode is not None:
        original.source["content"][MID_TURN_MODE_KEY] = original_mode
    facts = replace(make_ingress_facts(original.sender, source_kind=source_kind), physical_sender_is_human=True)
    await _admit_ready(
        gate,
        key,
        make_pending_event(original, room, source_kind=source_kind, facts=facts, payload_trusted=raw_audio),
    )
    edited: dict[str, object] = {"msgtype": "m.text", "body": "what is 3+3?"}
    if edited_mode is not None:
        edited[MID_TURN_MODE_KEY] = edited_mode

    assert gate.apply_pending_edit(
        room_id=room.room_id,
        source_event_id="$queued:localhost",
        sender="@user:localhost",
        body="what is 3+3?",
        new_content=edited,
        for_another_participant=None,
    )
    (pending,) = gate._queued_pending_events(key)
    content = pending.event.source["content"]
    assert content["body"] == "what is 3+3?"
    assert content.get(MID_TURN_MODE_KEY) == original_mode
    assert edited.get(MID_TURN_MODE_KEY) == edited_mode
    await gate.drain_all()
    assert dispatch.await_args is not None
    assert dispatch.await_args.args[0].mid_turn_mode is expected_mode


@pytest.mark.parametrize(("off_room", "expected"), [(False, MidTurnMode.STEER), (True, MidTurnMode.QUEUE)])
def test_textless_upload_resolves_handoff_mode(*, off_room: bool, expected: MidTurnMode) -> None:
    """A bare upload can steer unless it explicitly addresses an absent agent."""
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    image = _image_event("$image:localhost", 1_774_019_700_000)
    image.source["content"][MID_TURN_MODE_KEY] = "steer"
    facts = replace(make_ingress_facts(image.sender, source_kind=IMAGE_SOURCE_KIND), physical_sender_is_human=True)
    pending = make_pending_event(image, room, source_kind=IMAGE_SOURCE_KIND, facts=facts)
    pending.off_room_address = off_room
    batch = build_prepared_turn(
        requester_coalescing_key(room.room_id, None, image.sender),
        [pending],
        queues_other_run=nothing_else_queued,
    )
    assert batch.mid_turn_mode is expected
    assert batch.payload.off_room_address is off_room


@pytest.mark.parametrize(
    ("closing_mode", "sibling_mode", "overrides_address", "expected"),
    [
        ("steer", None, False, MidTurnMode.QUEUE),
        ("steer", "queue", False, MidTurnMode.QUEUE),
        ("steer", "steer", False, MidTurnMode.STEER),
        ("steer", None, True, MidTurnMode.STEER),
        ("auto", None, False, MidTurnMode.AUTO),
        ("queue", None, False, MidTurnMode.QUEUE),
    ],
)
def test_submission_handoff_folds_mode_per_effective_address(
    closing_mode: str,
    sibling_mode: str | None,
    expected: MidTurnMode,
    *,
    overrides_address: bool,
) -> None:
    """An inherited off-room address downgrades only its own send's Steer, not an independent one."""
    photo = _image_pending("$photo", 1_000, submission=_open())
    photo.off_room_address = True
    caption = _pending(_text_event("$caption", "Look at this", 1_010, submission=_final()))
    caption.event.source["content"][MID_TURN_MODE_KEY] = closing_mode
    if overrides_address:
        caption.event = replace(caption.event, for_another_participant=False)
    events = [photo, caption]
    if sibling_mode is not None:
        sibling = _pending(_text_event("$sibling", "One more thing", 1_020))
        sibling.event.source["content"][MID_TURN_MODE_KEY] = sibling_mode
        events.append(sibling)
    batch = build_prepared_turn(
        requester_coalescing_key(photo.room.room_id, None, photo.event.sender),
        events,
        queues_other_run=nothing_else_queued,
    )
    assert batch.mid_turn_mode is expected
    assert batch.payload.off_room_address is not overrides_address
    assert caption.event.source["content"][MID_TURN_MODE_KEY] == closing_mode


def test_batch_facts_take_latest_evidence_priority_modality_and_deepest_hook_chain() -> None:
    """A batch runs on its latest event's sender and requester evidence, with the batch's modality and hook depth."""
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    voice = make_pending_event(
        _text_event("$voice:localhost", "voice", 1_774_019_700_000),
        room,
        source_kind=VOICE_SOURCE_KIND,
        facts=make_ingress_facts("@user:localhost", source_kind=VOICE_SOURCE_KIND, message_received_depth=1),
    )
    text = make_pending_event(
        _text_event("$text:localhost", "text", 1_774_019_760_000),
        room,
        source_kind=MESSAGE_SOURCE_KIND,
        facts=make_ingress_facts("@user:localhost", message_received_depth=2, discovery_event_id="$routed:localhost"),
    )

    turn = build_prepared_turn(
        requester_coalescing_key(room.room_id, None, "@user:localhost"),
        [voice, text],
        queues_other_run=nothing_else_queued,
    )

    assert turn.facts.source_kind == VOICE_SOURCE_KIND
    assert turn.facts.origin.source_kind == VOICE_SOURCE_KIND
    assert turn.facts.message_received_depth == 2
    assert turn.facts.discovery_event_id == "$routed:localhost"
    assert turn.facts.run_requester_id == "@user:localhost"
    assert turn.handled_turn.discovery_event_ids == ("$routed:localhost",)


@pytest.mark.parametrize("first_author", ["@user:localhost", "@bridge:localhost"])
def test_batch_human_authorship_requires_the_same_physical_author(first_author: str) -> None:
    """Two aliases can share a reply, but must not share a scratch authorship proof."""
    user = "@user:localhost"
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    pending = [
        make_pending_event(
            _text_event(f"$text{index}:localhost", "text", 1_774_019_700_000 + index),
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            facts=replace(make_ingress_facts(author, requester_user_id=user), physical_sender_is_human=True),
        )
        for index, author in enumerate((first_author, user))
    ]
    turn = build_prepared_turn(
        requester_coalescing_key(room.room_id, None, user),
        pending,
        queues_other_run=nothing_else_queued,
    )
    assert turn.facts.physical_sender_is_human
    assert turn.facts.origin._human_authored == (first_author == user)


def test_batch_facts_keep_the_first_relayed_original_sender() -> None:
    """The first trusted relayed sender in a batch stays its original sender, with its own human bit."""
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    relayed = make_pending_event(
        _text_event("$relayed:localhost", "relayed", 1_774_019_700_000),
        room,
        source_kind=MESSAGE_SOURCE_KIND,
        facts=make_ingress_facts(
            "@mindroom_router:localhost",
            requester_user_id="@user:localhost",
            original_sender="@user:localhost",
            original_sender_is_human=True,
        ),
    )
    plain = make_pending_event(
        _text_event("$plain:localhost", "plain", 1_774_019_760_000),
        room,
        source_kind=MESSAGE_SOURCE_KIND,
        facts=make_ingress_facts("@mindroom_router:localhost", requester_user_id="@user:localhost"),
    )

    turn = build_prepared_turn(
        requester_coalescing_key(room.room_id, None, "@user:localhost"),
        [relayed, plain],
        queues_other_run=nothing_else_queued,
    )

    assert (turn.facts.original_sender, turn.facts.original_sender_is_human) == ("@user:localhost", True)


def test_build_prepared_turn_rejects_batch_mixing_an_agent_reply_with_its_humans_message() -> None:
    """A reply an agent wrote for a human runs as that human but never shares a batch with the human's own message."""
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    agent_event = _text_event("$agent:localhost", "for you", 1_774_019_700_000)
    agent_event.sender = "@mindroom_research:localhost"

    with pytest.raises(ValueError, match="multiple requesters"):
        build_prepared_turn(
            active_follow_up_coalescing_key("!room:localhost", "$thread:localhost"),
            [
                make_pending_event(
                    agent_event,
                    room,
                    source_kind=MESSAGE_SOURCE_KIND,
                    facts=make_ingress_facts(agent_event.sender, acting_requester_id="@user:localhost"),
                ),
                make_pending_event(
                    _text_event("$human:localhost", "me too", 1_774_019_760_000),
                    room,
                    source_kind=MESSAGE_SOURCE_KIND,
                ),
            ],
            queues_other_run=nothing_else_queued,
        )


def test_build_prepared_turn_rejects_batch_mixing_hook_sources() -> None:
    """A batch runs as one hook, so two hooks' events never share one."""
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")

    with pytest.raises(ValueError, match="multiple hook sources"):
        build_prepared_turn(
            requester_coalescing_key(room.room_id, None, "@user:localhost"),
            [
                make_pending_event(
                    _text_event(event_id, body, 1_774_019_700_000),
                    room,
                    source_kind=MESSAGE_SOURCE_KIND,
                    hook_source=hook_source,
                )
                for event_id, body, hook_source in (
                    ("$a:localhost", "one", "plugin-a"),
                    ("$b:localhost", "two", "plugin-b"),
                )
            ],
            queues_other_run=nothing_else_queued,
        )


def test_only_a_single_source_turn_carries_a_command() -> None:
    """A command is one message's text; a batch of several carries none, whatever its last message says."""
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    key = requester_coalescing_key(room.room_id, None, "@user:localhost")
    first = make_pending_event(_text_event("$a:localhost", "hello", 1_774_019_700_000), room, source_kind="message")
    command = make_pending_event(_text_event("$b:localhost", "!help", 1_774_019_760_000), room, source_kind="message")

    single = build_prepared_turn(key, [command], queues_other_run=nothing_else_queued)
    batch = build_prepared_turn(key, [first, command], queues_other_run=nothing_else_queued)

    assert single.command is not None
    assert single.command.type is CommandType.HELP
    assert batch.command is None


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [1, 2])
async def test_queued_message_edited_into_a_command(queued: int) -> None:
    """A lone queued message edited into a command dispatches as that command; the second of two stays conversation."""
    turns: list[PreparedTurn] = []

    async def dispatch_batch(turn: PreparedTurn) -> None:
        turns.append(turn)

    gate = CoalescingGate(dispatch_turn=dispatch_batch, debounce_seconds=lambda: 60.0, is_shutting_down=lambda: False)
    room = nio.MatrixRoom("!room:localhost", "@mindroom:localhost")
    key = requester_coalescing_key(room.room_id, None, "@user:localhost")
    events = [
        _text_event(f"$m{index}:localhost", f"message {index}", 1_774_019_700_000 + index)
        for index in range(1, queued + 1)
    ]
    for event in events:
        await _admit_ready(gate, key, make_pending_event(event, room, source_kind=MESSAGE_SOURCE_KIND))

    assert gate.apply_pending_edit(
        room_id=room.room_id,
        source_event_id=events[-1].event_id,
        sender="@user:localhost",
        body="!help",
        new_content={"msgtype": "m.text", "body": "!help"},
        for_another_participant=None,
    )
    queued_events = list(gate._queued_pending_events(key))
    assert [pending.event.event_id for pending in queued_events] == [event.event_id for event in events]
    turn = build_prepared_turn(key, queued_events, queues_other_run=nothing_else_queued)
    await gate.drain_all()

    if queued == 1:
        assert turn.command is not None
        assert turn.command.type is CommandType.HELP
        assert [dispatched.command for dispatched in turns] == [turn.command]
    else:
        assert turn.command is None
