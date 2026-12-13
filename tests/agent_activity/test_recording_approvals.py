"""Project committed approval card signals into the activity index."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal
from unittest.mock import Mock

import pytest

from mindroom.agent_activity.classify import action_id
from mindroom.agent_activity.models import now_ms
from mindroom.config.main import Config
from mindroom.event_journal import approval_signals
from mindroom.event_journal.approval_calls import ApprovalCall, CallKey, approval_arguments_digest
from mindroom.event_journal.approval_cards import ApprovalCardReservation
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from tests.agent_activity.helpers import ALIAS, ALICE, ROOM, activity_config
from tests.approval_continuation_helpers import approval_continuation
from tests.reply_span_helpers import paused_for_approval
from tests.runtime_fixture_helpers import test_runtime_paths as runtime_paths_for

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mindroom.event_journal.approval_calls import DecisionStatus
    from mindroom.event_journal.backend import Transaction


def _decided(
    card: approval_signals.ShownCard,
    status: DecisionStatus,
    payload: Mapping[str, object],
) -> approval_signals.DecidedCard:
    return approval_signals.DecidedCard(
        card.delivery_id,
        card.card_event_id,
        card.room_id,
        status,
        None,
        None,
        False,
        payload,
        card.principal_id,
        card.sender_principal_id,
    )


@pytest.mark.asyncio
async def test_runtime_follows_only_committed_approval_signals_and_drains_on_shutdown(tmp_path: Path) -> None:
    """Shown, approved, denied, and expired cards share the lifecycle of the runtime-owned index."""
    paths = runtime_paths_for(tmp_path)
    config = activity_config()
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=config, api_enabled=False)
    await runtime._bind_event_journal()
    journal = runtime.event_journal_store()
    bound = runtime.embedded_runtime()
    assert bound.redacted_event_ids is not None
    assert bound.activity_store is not None
    payload = {
        "agent_name": "helper",
        "requester_id": ALICE,
        "tool_name": "example_tool",
        "thread_id": "$thread",
        "requested_at": datetime.now(UTC).isoformat(),
        "arguments": {"password": "fixture-password", "path": "fixture-approval-path"},
        "full_arguments": {"extra": "not part of the preview"},
    }
    key = CallKey.detached("run", "call")

    def send_then_rollback(tx: Transaction) -> None:
        approval_signals.shown(tx, approval_signals.ShownCard("lost", "$lost", ROOM, payload))
        msg = "write refused"
        raise ValueError(msg)

    try:
        with pytest.raises(ValueError, match="write refused"):
            await journal.backend.write(send_then_rollback)
        for status in ("pending", "approved", "denied", "expired"):
            card = approval_signals.ShownCard(status, f"${status}", ROOM, payload, "journal-owner", "helper@account")
            await journal.backend.write(lambda tx, card=card: approval_signals.shown(tx, card))
            if status != "pending":
                decision = _decided(card, status, payload)
                await journal.backend.write(lambda tx, decision=decision: approval_signals.decided(tx, key, decision))
                await journal.backend.write(lambda tx, card=card: approval_signals.shown(tx, card))
    finally:
        await runtime.stop()
    records = await bound.activity_store.read("1", (), 20)
    assert len(records) == 4
    actions = {record.detail.action_id: record.detail for record in records}
    for status, expected in (
        ("pending", ("running", {"raw_status": "pending_approval"})),
        ("approved", ("approved", {})),
        ("denied", ("denied", {"raw_status": "denied"})),
        ("expired", ("expired", {"raw_status": "expired"})),
    ):
        row = actions[action_id("approval", "journal-owner", status)]
        assert (row.status, row.metadata) == expected
        assert row.summary == {
            "pending": "Tool approval requested",
            "expired": "Tool approval expired",
        }.get(status, "Tool approval decided")
        assert (row.tool_name, row.event_id, row.thread_id) == ("example_tool", f"${status}", "$thread")
        assert row.redacted_args_preview is None
        assert row.redacted_result_preview is None
    database = bound.activity_store.path.read_bytes()
    for argument in (b"fixture-password", b"fixture-approval-path", b"not part of the preview"):
        assert argument not in database


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "arguments", "private_value"),
    [
        ("read_notes", {"path": "encrypted-fixture-path"}, "encrypted-fixture-path"),
        ("sharing_read", {"action": "get_item", "item_id": "private-fixture-id"}, "private-fixture-id"),
        (
            "call_tool",
            {"name": "sharing_write", "arguments": {"action": "stage_item", "title": "private-fixture-title"}},
            "private-fixture-title",
        ),
    ],
)
async def test_approval_audit_keeps_arguments_in_the_matrix_card(
    tmp_path: Path,
    tool: str,
    arguments: dict[str, object],
    private_value: str,
) -> None:
    """Even innocuous-looking fields can belong to a card the audit reader cannot decrypt."""
    runtime = _MultiAgentOrchestrator(
        runtime_paths=runtime_paths_for(tmp_path),
        config=activity_config(),
        api_enabled=False,
    )
    await runtime._bind_event_journal()
    try:
        journal = runtime.event_journal_store()
        store = runtime.embedded_runtime().activity_store
        assert store is not None
        payload = {
            "agent_name": "helper",
            "requester_id": ALICE,
            "tool_name": tool,
            "requested_at": datetime.now(UTC).isoformat(),
            "arguments": arguments,
        }
        card = approval_signals.ShownCard("share", "$card", ROOM, payload, "journal-owner", "helper@account")
        await journal.backend.write(lambda tx: approval_signals.shown(tx, card))
    finally:
        await runtime.stop()
    [row] = await store.read("1", (), 2)
    assert (row.detail.tool_name, row.detail.event_id) == (tool, "$card")
    assert row.detail.redacted_args_preview is None
    assert private_value not in row.detail.model_dump_json()
    assert private_value.encode() not in store.path.read_bytes()


@pytest.mark.asyncio
async def test_approval_settles_after_requester_alias_changes_on_reload(tmp_path: Path) -> None:
    """A terminal signal settles the same card without changing its original attribution."""
    runtime = _MultiAgentOrchestrator(
        runtime_paths=runtime_paths_for(tmp_path),
        config=activity_config(),
        api_enabled=False,
    )
    await runtime._bind_event_journal()
    journal = runtime.event_journal_store()
    store = runtime.embedded_runtime().activity_store
    assert store is not None
    requested_at = datetime.now(UTC)
    payload = {
        "agent_name": "helper",
        "requester_id": ALIAS,
        "tool_name": "example_tool",
        "requested_at": requested_at.isoformat(),
        "arguments": {"path": "original-preview"},
    }
    card = approval_signals.ShownCard("card", "$card", ROOM, payload, "journal-owner", "helper@account")
    try:
        await journal.backend.write(lambda tx: approval_signals.shown(tx, card))
        runtime.config = Config.model_validate(
            {
                "agents": {"helper": {"display_name": "Helper", "private": {"per": "user"}}},
                "authorization": {"aliases": {ALICE: [ALIAS]}},
            },
        )
        decision = _decided(card, "expired", payload | {"arguments": {"path": "later-preview"}})
        await journal.backend.write(lambda tx: approval_signals.decided(tx, CallKey.detached("run", "call"), decision))
    finally:
        await runtime.stop()
    [row] = await store.read("1", (), 2)
    assert row.timestamp_ms == int(requested_at.timestamp() * 1000)
    assert (row.agent_scope, row.detail.requester_user_id, row.detail.event_id) == ("shared", ALIAS, "$card")
    assert (row.detail.status, row.detail.metadata) == ("expired", {"raw_status": "expired"})
    assert row.detail.redacted_args_preview is None
    database = store.path.read_bytes()
    assert b"original-preview" not in database
    assert b"later-preview" not in database


@pytest.mark.asyncio
async def test_approval_expired_before_card_ack_has_no_preview_after_redaction(tmp_path: Path) -> None:
    """An expiry before the request card has an event ID must not leave an unmaskable preview."""
    paths = runtime_paths_for(tmp_path)
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=activity_config(), api_enabled=False)
    await runtime._bind_event_journal()
    journal = runtime.event_journal_store()
    store = runtime.embedded_runtime().activity_store
    assert store is not None
    agent = journal.principal("helper@alice")
    router = journal.principal("router@shared")
    shown = Mock()
    journal.approval_signals.follow_shown_cards(shown)
    arguments = {"path": "fixture-approval-preview"}
    continuation = approval_continuation(
        entity_name="helper",
        room_id=ROOM,
        requester_id=ALICE,
        runtime_generation="runtime-a",
        state="waiting",
        calls=(
            ApprovalCall(
                tool_call_id="call",
                tool_name="read_notes",
                invoking_agent="helper",
                expires_at_ns=1,
                human_approval_required=True,
                arguments_digest=approval_arguments_digest(arguments),
            ),
        ),
    )
    stamp = now_ms()
    try:
        await agent.admit(
            InboundEvent("$source", ROOM, "$thread", EventKind.MESSAGE, EventClass.ACTIONABLE, ALICE, stamp, {}),
            ProjectedEvent("$source", ROOM, "$thread", ALICE, stamp, {"body": "Read notes"}, None, None),
        )
        assert await paused_for_approval(agent, continuation) is not None
        assert await router.approvals.reserve_reply_cards(
            continuation_principal_id="helper@alice",
            continuation_id=continuation.approval_id,
            expected_generation=0,
            cards=(
                ApprovalCardReservation(
                    delivery_id="card",
                    tool_call_id="call",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id=ALICE,
                    approvable=True,
                    payload={
                        "approval_id": "card",
                        "continuation_id": continuation.approval_id,
                        "continuation_generation": 0,
                        "tool_call_id": "call",
                        "agent_name": "helper",
                        "requester_id": ALICE,
                        "tool_name": "read_notes",
                        "requested_at": datetime.now(UTC).isoformat(),
                        "status": "pending",
                        "arguments": arguments,
                    },
                ),
            ),
        )
        assert await router.claim_matrix_delivery(delivery_id="card", stage=DeliveryStage.INITIAL)
        decision = await router.approvals.resolve_approval_call(
            CallKey(continuation.approval_id, 0, "call"),
            requested_status="expired",
            reason=None,
        )
        assert decision.recorded
        await router.acknowledge_matrix_delivery(
            delivery_id="card",
            stage=DeliveryStage.INITIAL,
            event_id="$card",
            delivered_projections=(),
        )
        shown.assert_not_called()
        await agent.admit(
            InboundEvent("$redaction", ROOM, None, EventKind.REDACTION, EventClass.ACTIONABLE, ALICE, stamp + 1, {}),
            ProjectedEvent("$redaction", ROOM, None, ALICE, stamp + 1, {}, None, "$card"),
        )
        assert await journal.redacted_event_ids([(ROOM, "$card")]) == {(ROOM, "$card")}
    finally:
        await runtime.stop()
    [row] = await store.read("1", (), 2)
    assert row.detail.status == "expired"
    assert row.detail.metadata == {"raw_status": "expired"}
    assert row.detail.event_id is None
    assert row.detail.redacted_args_preview is None
    assert b"fixture-approval-preview" not in store.path.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize(("removed", "status"), [("helper", "approved"), ("sender", "denied"), ("sender", "expired")])
async def test_approval_settles_after_an_actor_is_removed_without_inserting(
    tmp_path: Path,
    removed: str,
    status: Literal["approved", "denied", "expired"],
) -> None:
    """A committed decision can only update an existing card once its original attribution is unavailable."""
    config = Config.model_validate(
        {"agents": {name: {"display_name": name, "private": {"per": "user"}} for name in ("helper", "sender")}},
    )
    runtime = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(tmp_path), config=config, api_enabled=False)
    await runtime._bind_event_journal()
    journal = runtime.event_journal_store()
    store = runtime.embedded_runtime().activity_store
    assert store is not None
    payload = {
        "agent_name": "helper",
        "requester_id": ALICE,
        "tool_name": "example_tool",
        "requested_at": datetime.now(UTC).isoformat(),
        "arguments": {"path": "original-preview"},
    }
    card = approval_signals.ShownCard("shown", "$shown", ROOM, payload, "journal-owner", "sender@account")
    try:
        await journal.backend.write(lambda tx: approval_signals.shown(tx, card))
        runtime.config = config.model_copy(
            update={"agents": {name: agent for name, agent in config.agents.items() if name != removed}},
        )
        for delivery_id in (card.delivery_id, "unseen"):
            decision = _decided(
                replace(card, delivery_id=delivery_id),
                status,
                payload | {"arguments": {"path": "later-preview"}},
            )
            await journal.backend.write(
                lambda tx, decision=decision: approval_signals.decided(tx, CallKey.detached("run", "call"), decision),
            )
    finally:
        await runtime.stop()
    [row] = await store.read("1", (), 2)
    assert row.detail.action_id == action_id("approval", card.principal_id, card.delivery_id)
    assert (row.agent_scope, row.detail.requester_user_id, row.detail.event_id) == ("private", ALICE, "$shown")
    assert row.detail.status == status
    assert row.detail.summary == ("Tool approval expired" if status == "expired" else "Tool approval decided")
    assert row.detail.metadata == ({"raw_status": status} if status != "approved" else {})
    assert row.detail.redacted_args_preview is None
    database = store.path.read_bytes()
    assert b"original-preview" not in database
    assert b"later-preview" not in database
