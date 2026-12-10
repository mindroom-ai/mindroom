"""Durable Matrix sends retain one event across retries and process restarts."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import nio
import pytest

from mindroom.constants import TURN_RESTRICTIONS_KEY
from mindroom.custom_tools import matrix_message_idempotency as durable
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.delegation.lifecycle import child_run_context, start_child_turn
from mindroom.durable_write import write_json_file_durable
from mindroom.file_locks import async_exclusive_file_lock
from mindroom.matrix.content_keys import THREAD_SUMMARY_CONTENT_KEY
from mindroom.matrix.state import matrix_state_for_runtime
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_restrictions import (
    _MALFORMED_TURN_RESTRICTIONS,
    AUTOMATION_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.identity_helpers import entity_ids
from tests.matrix_state_helpers import save_matrix_state
from tests.support.delivery import make_latest_thread_event_id_mock, make_thread_reply_lookup
from tests.test_background_delegation import _prepared_child
from tests.test_matrix_agent_discovery import context as context  # noqa: PLC0414

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from unittest.mock import AsyncMock

    from mindroom.thread_summary.schedule import _ThreadSummaryBaselines
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]


class MatrixTransport:
    """Record actual transport events, deduplicating Matrix transaction IDs."""

    def __init__(self) -> None:
        self.events: dict[str, dict[str, Any]] = {}
        self.attempts: list[dict[str, Any]] = []
        self.lose_response = False

    async def room_send(self, **kwargs: Any) -> nio.RoomSendResponse:  # noqa: ANN401
        """Accept a transport event before optionally losing its response."""
        self.attempts.append(json.loads(json.dumps(kwargs)))
        transaction = kwargs.get("tx_id") or f"ordinary-{len(self.attempts)}"
        self.events.setdefault(transaction, json.loads(json.dumps(kwargs)))
        if self.lose_response:
            self.lose_response = False
            msg = "response lost after acceptance"
            raise TimeoutError(msg)
        return nio.RoomSendResponse(f"${transaction}", kwargs["room_id"])


@pytest.fixture
def transport(context: ToolRuntimeContext) -> MatrixTransport:
    """Use real Matrix preparation and delivery with an in-memory homeserver."""
    MatrixMessageTools._recent_actions.clear()
    context.client.device_id = "DEVICE"
    context.client.olm = None
    context.client.user_id = "@actual_general:localhost"
    cast(
        "AsyncMock",
        context.conversation_reader.latest_thread_event_id,
    ).side_effect = make_latest_thread_event_id_mock().side_effect
    server = MatrixTransport()
    cast("AsyncMock", context.client.room_send).side_effect = server.room_send
    return server


async def test_repeated_key_replays_first_event(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
) -> None:
    """Changed text and a fresh tool instance must return the first receipt."""
    with tool_runtime_context(context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="first",
                recipient="general",
                new_thread=True,
                idempotency_key="event-1",
            ),
        )
        second = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="changed",
                recipient="code",
                idempotency_key="event-1",
            ),
        )
    assert first["status"] == "ok"
    assert second == first
    assert first["thread_id"] == first["event_id"]
    assert len(transport.events) == len(transport.attempts) == 1
    assert next(iter(transport.events.values()))["content"]["body"].endswith("first")


@pytest.mark.parametrize("pending", [False, True], ids=["completed", "pending"])
async def test_a_replayed_threaded_send_does_not_resolve_its_thread_again(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    *,
    pending: bool,
) -> None:
    """A prepared send can replay into the active thread without resolving its target again."""
    context = replace(context, relations=make_thread_reply_lookup("$reply-in-thread:localhost", "$root:localhost"))
    lookups = cast("AsyncMock", context.relations.runtime.client.room_get_event)
    transport.lose_response = pending
    with tool_runtime_context(context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="into the thread",
                thread_id="$reply-in-thread:localhost",
                idempotency_key="threaded",
            ),
        )
    replying = replace(context, target=context.target.with_thread_root("$root:localhost"), _matrix_reply_available=True)
    with tool_runtime_context(replying):
        second = json.loads(await MatrixMessageTools().matrix_message(action="send", idempotency_key="threaded"))
    assert first["status"] == ("error" if pending else "ok")
    assert second["status"] == "ok"
    assert second["thread_id"] == "$root:localhost"
    assert len(transport.events) == 1
    assert len(transport.attempts) == (2 if pending else 1)
    if not pending:
        assert second == first
    lookups.assert_awaited_once()


async def test_rejected_same_thread_send_leaves_key_available(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
) -> None:
    """Reject before preparing anything, so the same key can be used for a different destination."""
    with tool_runtime_context(replace(context, _matrix_reply_available=True)):
        tool = MatrixMessageTools()
        refused = json.loads(await tool.matrix_message(action="send", message="duplicate", idempotency_key="key"))
        assert refused["status"] == "error"
        assert "normal response" in refused["message"]
        assert not transport.attempts

        sent = json.loads(
            await tool.matrix_message(action="send", message="separate", new_thread=True, idempotency_key="key"),
        )
    assert sent["status"] == "ok"
    assert sent["thread_id"] == sent["event_id"]
    [event] = transport.events.values()
    assert event["content"]["body"] == "separate"


@pytest.mark.parametrize("failure", ["transport", "receipt", "receipt_fsync"])
async def test_retry_after_uncertain_delivery_preserves_payload(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Lost acknowledgement or receipt cannot create a second transport event."""
    original_write = write_json_file_durable

    def fail_receipt(path: Path, payload: object, **kwargs: Any) -> None:  # noqa: ANN401
        completed = any(row["event_id"] is not None for row in cast("dict", payload)["sends"].values())
        if not completed or failure == "receipt_fsync":
            original_write(path, payload, **kwargs)
        if completed:
            msg = "receipt storage unavailable"
            raise OSError(msg)

    if failure == "transport":
        transport.lose_response = True
    else:
        monkeypatch.setattr(durable, "write_json_file_durable", fail_receipt)
    with tool_runtime_context(context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="original @code",
                recipient="general",
                new_thread=True,
                idempotency_key="retry",
            ),
        )
        assert first["status"] == "error"
        assert len(transport.events) == 1
        if failure != "transport":
            still_unavailable = json.loads(
                await MatrixMessageTools().matrix_message(action="send", message="changed", idempotency_key="retry"),
            )
            assert still_unavailable["status"] == "error"
        monkeypatch.setattr(durable, "write_json_file_durable", original_write)
        second = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="changed",
                recipient="code",
                thread_id="room",
                idempotency_key="retry",
            ),
        )
    assert second["status"] == "ok"
    assert second["thread_id"] == second["event_id"]
    assert len(transport.events) == 1
    assert all(attempt == transport.attempts[0] for attempt in transport.attempts)
    assert transport.attempts[0]["content"]["m.mentions"] == {"user_ids": ["@actual_general:localhost"]}
    assert "m.relates_to" not in transport.attempts[0]["content"]


async def test_concurrent_retries_have_one_transport_event(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
) -> None:
    """Independent tool instances serialize receipt preparation and delivery."""
    with tool_runtime_context(context):
        results = await asyncio.gather(
            *(
                MatrixMessageTools().matrix_message(
                    action="send",
                    message=f"text {index}",
                    idempotency_key="concurrent",
                )
                for index in range(6)
            ),
        )
    assert all(json.loads(result)["status"] == "ok" for result in results)
    assert len(set(results)) == len(transport.events) == len(transport.attempts) == 1


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("field", ["user_id", "device_id"])
async def test_changed_matrix_identity_fails_closed(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    pending: bool,
    field: str,
) -> None:
    """A different Matrix transaction scope must never acknowledge or resend a claim."""
    transport.lose_response = pending
    with tool_runtime_context(context):
        await MatrixMessageTools().matrix_message(action="send", message="first", idempotency_key="identity")
        setattr(context.client, field, "changed")
        result = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="retry", idempotency_key="identity"),
        )
    assert result["status"] == "error"
    assert "sender or device" in result["message"]
    assert len(transport.attempts) == 1


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("revoke", ["actor", "recipient"])
async def test_revoked_authority_is_rechecked_for_stored_target(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    pending: bool,
    revoke: str,
) -> None:
    """Neither pending payloads nor completed receipts bypass current permissions."""
    transport.lose_response = pending
    config = context.config.model_copy(deep=True)
    live_context = replace(context, config_provider=lambda: config)
    with tool_runtime_context(live_context):
        await MatrixMessageTools().matrix_message(
            action="send",
            message="first",
            recipient="code",
            idempotency_key="revoked",
        )
        access = config.agents["general" if revoke == "actor" else "code"].access
        assert access is not None
        access.users = []
        result = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="retry", idempotency_key="revoked"),
        )
    assert result["status"] == "error"
    assert len(transport.attempts) == 1


@pytest.mark.parametrize("pending", [False, True])
async def test_recipient_moved_to_another_account_fails_closed(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    pending: bool,
) -> None:
    """A retry never sends to or acknowledges a recipient whose name now belongs to another Matrix account."""
    transport.lose_response = pending
    with tool_runtime_context(context):
        await MatrixMessageTools().matrix_message(
            action="send",
            message="first",
            recipient="code",
            idempotency_key="moved",
        )
        moved = entity_ids(context.config, context.runtime_paths, usernames={"code": "moved_code"})["code"]
        assert context.room is not None
        context.room.add_member(moved.full_id, "Code", None)
        result = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="retry", idempotency_key="moved"),
        )
    assert result["status"] == "error"
    assert result["message"] == "The original Matrix recipient is no longer available."
    assert len(transport.attempts) == 1


async def test_requester_aliases_share_receipts(context: ToolRuntimeContext, transport: MatrixTransport) -> None:
    """Canonical requester identity scopes receipts even across bridge aliases."""
    context.config.authorization.aliases = {"@alice:localhost": ["@bridge_alice:localhost"]}
    with tool_runtime_context(replace(context, requester_id="@bridge_alice:localhost")):
        first = await MatrixMessageTools().matrix_message(action="send", message="first", idempotency_key="alias")
    with tool_runtime_context(context):
        second = await MatrixMessageTools().matrix_message(action="send", message="second", idempotency_key="alias")
    assert first == second
    assert json.loads(first)["status"] == "ok"
    assert len(transport.events) == 1


@pytest.mark.parametrize("pending", [False, True])
async def test_completed_receipts_expire_but_pending_sends_do_not(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    monkeypatch: pytest.MonkeyPatch,
    pending: bool,
) -> None:
    """Eight days bounds completed deduplication without expiring uncertain sends."""
    now = time.time()
    transport.lose_response = pending
    with tool_runtime_context(context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="first", idempotency_key="retention"),
        )
        monkeypatch.setattr(time, "time", lambda: now + 9 * 86400)
        second = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="second", idempotency_key="retention"),
        )
    assert second["status"] == "ok"
    assert len(transport.events) == (1 if pending else 2)
    if not pending:
        assert first["event_id"] != second["event_id"]
    assert transport.attempts[-1]["content"]["body"] == ("first" if pending else "second")
    root = context.runtime_paths.control_state_root
    assert root is not None
    stored = json.loads(next((root / "matrix_message_sends").glob("*.json")).read_text())
    assert len(stored["sends"]) == 1
    assert next(iter(stored["sends"].values()))["payload"] is None


@pytest.mark.parametrize(
    "arguments",
    [
        {"action": "send", "idempotency_key": ""},
        {"action": "send", "idempotency_key": " "},
        {"action": "send", "idempotency_key": "x" * 257},
        {"action": "read", "idempotency_key": "key"},
        {"action": "edit", "event_id": "$event", "idempotency_key": "key"},
        {"action": "react", "event_id": "$event", "idempotency_key": "key"},
        {"action": "send", "attachments": ["att_file"], "idempotency_key": "key"},
        {"action": "send", "message": " ", "idempotency_key": "key"},
    ],
)
async def test_invalid_keyed_sends_never_send(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    arguments: dict[str, Any],
) -> None:
    """Only valid text sends may create durable send state or transport events."""
    with tool_runtime_context(context):
        result = json.loads(await MatrixMessageTools().matrix_message(**{"message": "text", **arguments}))
    assert result["status"] == "error"
    assert not transport.events


async def test_blank_attachments_keep_a_keyed_send_text_only(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
) -> None:
    """Blank attachment entries are dropped, so a repeated keyed text send still sends once."""
    with tool_runtime_context(context):
        first, second = [
            json.loads(
                await MatrixMessageTools().matrix_message(
                    action="send",
                    message="text",
                    attachments=[" "],
                    idempotency_key="key",
                ),
            )
            for _ in range(2)
        ]
    assert first["status"] == "ok"
    assert second == first
    assert len(transport.events) == len(transport.attempts) == 1


async def test_unkeyed_repeats_still_send_each_time(context: ToolRuntimeContext, transport: MatrixTransport) -> None:
    """Ordinary sends retain their existing non-idempotent behavior."""
    with tool_runtime_context(context):
        first = json.loads(await MatrixMessageTools().matrix_message(action="send", message="same"))
        second = json.loads(await MatrixMessageTools().matrix_message(action="send", message="same"))
    assert first["status"] == second["status"] == "ok"
    assert first["event_id"] != second["event_id"]
    assert len(transport.events) == 2


async def test_cancellation_after_acceptance_preserves_pending_send(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
) -> None:
    """Cancellation releases the lock but keeps the accepted event's transaction."""
    accepted = asyncio.Event()
    never = asyncio.Event()

    async def pause_response(**kwargs: Any) -> nio.RoomSendResponse:  # noqa: ANN401
        response = await transport.room_send(**kwargs)
        accepted.set()
        await never.wait()
        return response

    cast("AsyncMock", context.client.room_send).side_effect = pause_response
    with tool_runtime_context(context):
        pending = asyncio.create_task(
            MatrixMessageTools().matrix_message(action="send", message="first", idempotency_key="cancel"),
        )
        await accepted.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        cast("AsyncMock", context.client.room_send).side_effect = transport.room_send
        receipt = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="changed", idempotency_key="cancel"),
        )
    assert receipt["status"] == "ok"
    assert len(transport.events) == 1
    assert len(transport.attempts) == 2
    assert transport.attempts[0] == transport.attempts[1]


async def test_claim_denies_room_the_requester_has_not_joined(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
) -> None:
    """The claim re-check must refuse a target room the requester does not belong to."""
    room_id = "!other:localhost"
    context.client.rooms[room_id] = nio.MatrixRoom(room_id, context.client.user_id)
    cast("AsyncMock", context.client.joined_members).return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(user_id="@victim:localhost", display_name="Victim", avatar_url=None)],
        room_id=room_id,
    )
    with (
        tool_runtime_context(context),
        pytest.raises(durable.MatrixMessageIdempotencyError, match="Not authorized to send to the target room"),
    ):
        async with durable.claim_matrix_message_send(context, room_id, "unjoined"):
            pass  # pragma: no cover - the claim must refuse before yielding
    assert transport.attempts == []


async def test_room_alias_reuses_receipt(context: ToolRuntimeContext, transport: MatrixTransport) -> None:
    """Room names and resolved IDs must address the same receipt scope."""
    state = matrix_state_for_runtime(context.runtime_paths)
    state.add_room("lobby", room_id=context.room_id, alias="#lobby:localhost", name="Lobby")
    save_matrix_state(state, context.runtime_paths)
    with tool_runtime_context(context):
        first = await MatrixMessageTools().matrix_message(
            action="send",
            message="first",
            room_id="lobby",
            idempotency_key="room",
        )
        second = await MatrixMessageTools().matrix_message(
            action="send",
            message="second",
            room_id=context.room_id,
            idempotency_key="room",
        )
    assert first == second
    assert json.loads(first)["status"] == "ok"
    assert len(transport.attempts) == 1


@pytest.mark.parametrize("scope", ["requester", "agent", "room"])
async def test_distinct_scopes_do_not_share_receipts(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    scope: str,
) -> None:
    """The same opaque key must not conflate independent sending principals or rooms."""
    with tool_runtime_context(context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="first", idempotency_key="scoped"),
        )
    changed = context
    room_id = context.room_id
    if scope == "requester":
        access = context.config.agents["general"].access
        assert access is not None
        access.users.append("@bob:localhost")
        changed = replace(context, requester_id="@bob:localhost")
    elif scope == "agent":
        changed = replace(context, agent_name="code")
    else:
        room_id = "!other:localhost"
        context.client.rooms[room_id] = nio.MatrixRoom(room_id, context.client.user_id)
        cast("AsyncMock", context.client.joined_members).return_value = nio.JoinedMembersResponse(
            members=[nio.RoomMember(user_id="@alice:localhost", display_name="Alice", avatar_url=None)],
            room_id=room_id,
        )
    with tool_runtime_context(changed):
        second = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="second",
                room_id=room_id,
                idempotency_key="scoped",
            ),
        )
    assert first["status"] == second["status"] == "ok"
    assert first["event_id"] != second["event_id"]
    assert len(transport.events) == 2


async def test_invalid_store_never_resends(context: ToolRuntimeContext, transport: MatrixTransport) -> None:
    """Unreadable persisted state cannot silently discard a prior identity."""
    with tool_runtime_context(context):
        await MatrixMessageTools().matrix_message(action="send", message="first", idempotency_key="corrupt")
        root = context.runtime_paths.control_state_root
        assert root is not None
        next((root / "matrix_message_sends").glob("*.json")).write_text("not json")
        receipt = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="second", idempotency_key="corrupt"),
        )
    assert receipt["status"] == "error"
    assert len(transport.attempts) == 1


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("new_thread", [False, True])
async def test_recipient_mode_change_pauses_pending_thread(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    pending: bool,
    new_thread: bool,
) -> None:
    """Current room mode pauses pending threaded sends while completed receipts remain readable."""
    transport.lose_response = pending
    with tool_runtime_context(context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="first",
                recipient="general",
                new_thread=new_thread,
                idempotency_key="thread-mode",
            ),
        )
        context.config.agents["general"].thread_mode = "room"
        receipt = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="changed", idempotency_key="thread-mode"),
        )
        assert len(transport.attempts) == 1
        if pending:
            assert receipt["status"] == "error"
            assert "room conversations" in receipt["message"]
        else:
            assert receipt == first
        context.config.agents["general"].thread_mode = "thread"
        recovered = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="changed", idempotency_key="thread-mode"),
        )
    assert recovered["status"] == "ok"
    assert len(transport.events) == 1
    assert all(attempt == transport.attempts[0] for attempt in transport.attempts)


async def test_alias_revocation_while_waiting_for_lock_fails_closed(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queued send must resolve aliases from the authorization snapshot after locking."""
    context.config.authorization.aliases = {"@alice:localhost": ["@bridge_alice:localhost"]}
    original_lock = async_exclusive_file_lock

    @asynccontextmanager
    async def revoke_alias_after_lock(path: Path) -> AsyncIterator[None]:
        async with original_lock(path):
            context.config.authorization.aliases = {}
            yield

    monkeypatch.setattr(durable, "async_exclusive_file_lock", revoke_alias_after_lock)
    with tool_runtime_context(replace(context, requester_id="@bridge_alice:localhost")):
        receipt = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="first", idempotency_key="queued"),
        )
    assert receipt["status"] == "error"
    assert not transport.events


async def test_pending_write_uncertainty_prevents_retry_transport(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A visible pending row must be durably reaffirmed before any retry can send it."""
    original_write = write_json_file_durable
    pending_rows: list[dict[str, Any]] = []

    def fail_durability(path: Path, payload: object, **kwargs: Any) -> None:  # noqa: ANN401
        row = next(iter(cast("dict", payload)["sends"].values()))
        if row["event_id"] is None:
            pending_rows.append(json.loads(json.dumps(row)))
            original_write(path, payload, **kwargs)
        msg = "durable storage unavailable"
        raise OSError(msg)

    monkeypatch.setattr(durable, "write_json_file_durable", fail_durability)
    with tool_runtime_context(context):
        for message in ("first", "changed", "changed again"):
            result = json.loads(
                await MatrixMessageTools().matrix_message(
                    action="send",
                    message=message,
                    idempotency_key="pending-fsync",
                ),
            )
            assert result["status"] == "error"
            assert not transport.events
        assert len(pending_rows) == 3
        assert all(row == pending_rows[0] for row in pending_rows)
        monkeypatch.setattr(durable, "write_json_file_durable", original_write)
        result = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="recovered",
                idempotency_key="pending-fsync",
            ),
        )
    assert result["status"] == "ok"
    assert len(transport.events) == len(transport.attempts) == 1
    transaction_id = pending_rows[0]["transaction_id"]
    assert transport.attempts[0]["tx_id"] == transaction_id
    assert transport.attempts[0]["content"] == pending_rows[0]["payload"]
    assert result["event_id"] == f"${transaction_id}"


async def test_keyed_new_thread_with_title_replays_identically_without_duplicate_title(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    thread_summary_baselines: _ThreadSummaryBaselines,
) -> None:
    """A keyed titled new thread posts root and title once and replays identically."""
    with tool_runtime_context(context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="Ship release",
                new_thread=True,
                title="🚀 Ship",
                idempotency_key="titled-1",
            ),
        )
        second = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="changed",
                idempotency_key="titled-1",
            ),
        )
    assert first["status"] == "ok"
    assert first["title"] == "🚀 Ship"
    assert first["title_event_id"]
    assert second == first
    assert len(transport.events) == len(transport.attempts) == 2
    assert thread_summary_baselines.count(context.room_id, first["thread_id"]) == 1
    notice = transport.attempts[1]["content"]
    assert notice["msgtype"] == "m.notice"
    assert notice[THREAD_SUMMARY_CONTENT_KEY]["summary"] == "🚀 Ship"
    assert notice[THREAD_SUMMARY_CONTENT_KEY]["pinned"] is True


@pytest.mark.parametrize("mode", ["legacy-unrestricted", "legacy-restricted", "explicit-null", "malformed", "current"])
async def test_keyed_title_retains_original_and_retry_denials(
    mode: str,
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    thread_summary_baselines: _ThreadSummaryBaselines,
) -> None:
    """A pending title keeps both turns' denials, including across root receipt compaction."""
    initial_context = context
    restricted = mode in {"legacy-restricted", "current"}
    if restricted:
        scope = GitHubPRScope("source", context.requester_id, context.agent_name, context.room_id, "$thread", "a" * 64)
        policy = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope)
        initial_context = replace(context, turn_restrictions=policy)
    transport.lose_response = True
    with tool_runtime_context(initial_context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="Ship release",
                new_thread=True,
                title="🚀 Ship",
                idempotency_key="titled-retry",
            ),
        )
    assert first["status"] == "error"
    assert len(transport.events) == 1
    path = _receipt_store_path(context)
    saved = json.loads(path.read_text(encoding="utf-8"))
    [pending] = saved["sends"].values()
    if mode.startswith("legacy-"):
        pending.pop("title_turn_restrictions", None)
    elif mode in {"explicit-null", "malformed"}:
        pending["title_turn_restrictions"] = None if mode == "explicit-null" else "invalid"
    path.write_text(json.dumps(saved), encoding="utf-8")
    retry = TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY})) if restricted else TurnRestrictions()
    with tool_runtime_context(replace(context, turn_restrictions=retry)):
        second = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="changed",
                idempotency_key="titled-retry",
            ),
        )
        third = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="changed again",
                idempotency_key="titled-retry",
            ),
        )
    assert second["status"] == "ok"
    assert second["title"] == "🚀 Ship"
    assert second["title_event_id"]
    assert third == second
    assert len(transport.events) == 2
    assert len(transport.attempts) == 3
    assert thread_summary_baselines.count(context.room_id, second["thread_id"]) == 1
    title_content = transport.attempts[2]["content"]
    assert title_content[THREAD_SUMMARY_CONTENT_KEY]["summary"] == "🚀 Ship"
    assert transport.attempts[0]["content"].get(TURN_RESTRICTIONS_KEY) == (
        {"denied": [AUTOMATION_WRITE_CAPABILITY]} if restricted else None
    )
    assert transport.attempts[1]["content"] == transport.attempts[0]["content"]
    [row] = json.loads(path.read_text(encoding="utf-8"))["sends"].values()
    assert row["payload"] is None
    if restricted:
        assert row["title_turn_restrictions"] == {"denied": [AUTOMATION_WRITE_CAPABILITY]}
        expected = {"denied": [AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY]}
    elif mode in {"explicit-null", "malformed"}:
        assert "title_turn_restrictions" in row
        expected = _MALFORMED_TURN_RESTRICTIONS.to_dict()
    else:
        assert "title_turn_restrictions" not in row
        expected = None
    assert title_content.get(TURN_RESTRICTIONS_KEY) == expected


def _receipt_store_path(context: ToolRuntimeContext) -> Path:
    root = context.runtime_paths.control_state_root
    assert root is not None
    return next((root / "matrix_message_sends").glob("*.json"))


async def test_receipt_store_accepts_v1_without_title_fields_and_rejects_orphan_title_event_id(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
) -> None:
    """Existing v1 receipts lacking title keys replay cleanly, while orphan title_event_id fails closed."""
    with tool_runtime_context(context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="legacy", idempotency_key="v1-row"),
        )
        state_path = _receipt_store_path(context)
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        row = next(iter(raw["sends"].values()))
        row.pop("title", None)
        row.pop("title_event_id", None)
        state_path.write_text(json.dumps(raw), encoding="utf-8")

        replayed = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="changed", idempotency_key="v1-row"),
        )
        assert replayed == first
        assert "title" not in replayed
        assert "title_event_id" not in replayed

        row["title_event_id"] = "$orphan_title"
        state_path.write_text(json.dumps(raw), encoding="utf-8")
        corrupted = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="changed", idempotency_key="v1-row"),
        )
    assert corrupted["status"] == "error"
    assert "invalid identity or delivery state" in corrupted["message"]
    assert len(transport.events) == 1


async def test_keyed_title_retry_deduplicates_after_lost_title_ack_and_record_failure(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    monkeypatch: pytest.MonkeyPatch,
    thread_summary_baselines: _ThreadSummaryBaselines,
) -> None:
    """Lost title acknowledgements and failed title receipt writes never post duplicate title notices."""

    # Case 1: homeserver accepts the title notice, then its acknowledgement is lost.
    async def lose_title_ack(**kwargs: Any) -> nio.RoomSendResponse:  # noqa: ANN401
        if kwargs["content"].get("msgtype") == "m.notice":
            transport.lose_response = True
        return await transport.room_send(**kwargs)

    cast("AsyncMock", context.client.room_send).side_effect = lose_title_ack
    with tool_runtime_context(context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="Ship release",
                new_thread=True,
                title="🚀 Ship",
                idempotency_key="title-lost-ack",
            ),
        )
        assert first["status"] == "ok"
        assert first["event_id"] == first["thread_id"]
        assert "warning" in first
        assert "title_event_id" not in first
        assert len(transport.events) == 2

        cast("AsyncMock", context.client.room_send).side_effect = transport.room_send
        second = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="changed",
                idempotency_key="title-lost-ack",
            ),
        )
        third = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="changed again",
                idempotency_key="title-lost-ack",
            ),
        )
    assert second["status"] == "ok"
    assert second["event_id"] == first["event_id"]
    assert second["title"] == "🚀 Ship"
    assert second["title_event_id"] == f"${first['event_id'].removeprefix('$')}-title"
    assert third == second
    assert len(transport.events) == 2
    assert thread_summary_baselines.count(context.room_id, first["thread_id"]) == 1

    # Case 2: record_title fails on disk; retry deduplicates the notice and persists the same title_event_id.
    original_write = write_json_file_durable
    failed_title_write = False

    def fail_title_receipt_write(path: Path, payload: object, **kwargs: Any) -> None:  # noqa: ANN401
        nonlocal failed_title_write
        rows = cast("dict[str, dict[str, Any]]", cast("dict[str, Any]", payload)["sends"]).values()
        if not failed_title_write and any(
            row.get("title") == "🚀 Deploy v2" and row.get("title_event_id") for row in rows
        ):
            failed_title_write = True
            msg = "disk full while recording title"
            raise OSError(msg)
        original_write(path, payload, **kwargs)

    monkeypatch.setattr(durable, "write_json_file_durable", fail_title_receipt_write)
    with tool_runtime_context(context):
        first_rec = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="Deploy v2",
                new_thread=True,
                title="🚀 Deploy v2",
                idempotency_key="title-record-fail",
            ),
        )
        assert failed_title_write is True
        second_rec = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="changed",
                idempotency_key="title-record-fail",
            ),
        )
        attempts_after_recovery = len(transport.attempts)
        third_rec = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="changed again",
                idempotency_key="title-record-fail",
            ),
        )
    assert first_rec["status"] == "ok"
    assert second_rec == first_rec
    assert third_rec == first_rec
    assert len(transport.events) == 4
    assert len(transport.attempts) == attempts_after_recovery


async def test_keyed_send_with_nested_markdown_title_normalizes_once(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
    thread_summary_baselines: _ThreadSummaryBaselines,
) -> None:
    """Nested markdown titles normalize once and agree across initial send, notice, stored intent, and replay."""
    with tool_runtime_context(context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="Ship release",
                new_thread=True,
                title="**1. Deploy**",
                idempotency_key="nested-markdown-title",
            ),
        )
        second = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="changed",
                idempotency_key="nested-markdown-title",
            ),
        )
    assert first["status"] == "ok"
    assert first["title"] == "1. Deploy"
    assert second == first
    assert transport.attempts[1]["content"]["body"] == "1. Deploy"
    assert transport.attempts[1]["content"][THREAD_SUMMARY_CONTENT_KEY]["summary"] == "1. Deploy"
    state_path = _receipt_store_path(context)
    stored_row = next(iter(json.loads(state_path.read_text(encoding="utf-8"))["sends"].values()))
    assert stored_row["title"] == "1. Deploy"
    assert thread_summary_baselines.count(context.room_id, first["thread_id"]) == 1


async def test_untitled_receipts_omit_title_fields_for_v1_rollback_compatibility(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
) -> None:
    """Untitled keyed sends omit title and title_event_id from the persisted JSON receipt."""
    transport.lose_response = True
    with tool_runtime_context(context):
        pending = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="plain", idempotency_key="untitled"),
        )
        assert pending["status"] == "error"
        state_path = _receipt_store_path(context)
        pending_row = next(iter(json.loads(state_path.read_text(encoding="utf-8"))["sends"].values()))
        assert "title" not in pending_row
        assert "title_event_id" not in pending_row
        assert "title_turn_restrictions" not in pending_row

        completed = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="plain", idempotency_key="untitled"),
        )
        assert completed["status"] == "ok"
        completed_row = next(iter(json.loads(state_path.read_text(encoding="utf-8"))["sends"].values()))
        assert "title" not in completed_row
        assert "title_event_id" not in completed_row
        assert "title_turn_restrictions" not in completed_row


async def test_subagent_cannot_replay_keyed_send_to_inherited_thread(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
) -> None:
    """Hydrate the stored target before checking the child, not the retry's requested new thread."""
    config, owner, child = _prepared_child(context.runtime_paths)
    await start_child_turn(
        child,
        parent_run_id=None,
        config=config,
        runtime_paths=context.runtime_paths,
        caller_execution_identity=owner,
    )
    tool = MatrixMessageTools()
    with tool_runtime_context(context):
        first = json.loads(await tool.matrix_message(action="send", message="original", idempotency_key="stored"))
        assert first["status"] == "ok", first
        async with child_run_context(child, config=config, runtime_paths=context.runtime_paths):
            refused = json.loads(
                await tool.matrix_message(action="send", message="retry", new_thread=True, idempotency_key="stored"),
            )
        assert "notify_parent" in refused["message"]
        assert len(transport.attempts) == 1
