"""Thread origins on actual Matrix message and attachment delivery, including keyed replay."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, Mock, patch

import nio
import pytest
from nio.crypto.attachments import decrypt_attachment

from mindroom.attachments.storage import register_local_attachment
from mindroom.constants import TURN_RESTRICTIONS_KEY
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.matrix.thread_links import ORIGIN_KEY
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_restrictions import TurnRestrictions
from tests.matrix_state_helpers import room_state_from_room
from tests.support.thread_links import server as server  # noqa: PLC0414
from tests.test_matrix_agent_discovery import context as context  # noqa: PLC0414

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.support.thread_links import ThreadLinksMatrix

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]


async def test_keyed_same_room_start_carries_origin_on_the_actual_message(server: ThreadLinksMatrix) -> None:
    """A lost response does not create a second send or change the originating anchor."""
    work = server.context.room_id
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    server.lost_type = "m.room.message"
    with tool_runtime_context(server.context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="work here",
                new_thread=True,
                idempotency_key="origin",
            ),
        )
        second = json.loads(await MatrixMessageTools().matrix_message(action="send", idempotency_key="origin"))
    assert first["status"] == "error"
    assert second["status"] == "ok"
    assert len(server.transactions) == 1
    assert (
        server.attempts[0][2]["io.mindroom.origin"] == server.fixture["sameRoomOrigin"]["content"]["io.mindroom.origin"]
    )
    assert server.attempts[0] == server.attempts[1]


async def test_remote_marker_failure_and_replay_do_not_change_the_receipt(server: ThreadLinksMatrix) -> None:
    """Retry the same intent and marker ID, including after a source marker acknowledgement is lost."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    server.lost_type = "io.mindroom.thread.link"
    with tool_runtime_context(server.context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=notes,
                thread_id="$notes",
                message="memo",
                idempotency_key="cross-room",
            ),
        )
        second = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=notes, idempotency_key="cross-room"),
        )
    assert first["status"] == "ok"
    assert first == second
    sent, marker, repeated_marker = server.attempts
    assert marker == repeated_marker
    assert sent[2]["io.mindroom.origin"] == {"v": 1, "id": marker[2]["id"]}
    assert marker[0] == work
    assert marker[2]["event_id"] == "$suggestion"
    assert "$notes" not in json.dumps(marker[2])
    assert "$planning" not in json.dumps(sent[2])
    assert len(server.transactions) == 2
    assert (await server.tool())["links"][0]["evidence"][0]["kind"] == "sent"


def _register_sample_file(server: ThreadLinksMatrix, tmp_path: Path) -> ToolRuntimeContext:
    file = tmp_path / "example.txt"
    file.write_text("Sample attachment")
    assert register_local_attachment(
        tmp_path,
        file,
        kind="file",
        attachment_id="att_sample",
    )
    return replace(server.context, storage_path=tmp_path, attachment_ids=("att_sample",))


@pytest.mark.parametrize("mode", ["thread", "explicit-room", "room-mode", "encrypted"])
async def test_implicitly_grouped_text_and_file_put_origin_on_the_root(
    server: ThreadLinksMatrix,
    tmp_path: Path,
    mode: str,
) -> None:
    """The text that owns the attachment thread is the only message that carries the origin."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    ctx = _register_sample_file(server, tmp_path)
    if mode == "room-mode":
        ctx.config.agents["general"].thread_mode = "room"
    if mode == "encrypted":
        server.rooms[notes].encrypted = True
        ctx.client.olm = Mock()
    with tool_runtime_context(ctx):
        receipt = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=notes,
                message="file follows",
                attachments=["att_sample"],
                thread_id="room" if mode == "explicit-room" else None,
            ),
        )
    assert receipt["status"] == "ok", receipt
    root = receipt["event_id"]
    sent = [content for room, kind, content in server.attempts if room == notes and kind == "m.room.message"]
    text, attachment = sent
    assert ORIGIN_KEY not in attachment
    markers = [content for _, kind, content in server.attempts if kind == "io.mindroom.thread.link"]
    if mode == "thread":
        (marker,) = markers
        assert text[ORIGIN_KEY] == {"v": 1, "id": marker["id"]}
        assert (await server.tool())["links"][0]["thread_id"] == root
    else:
        assert ORIGIN_KEY not in text
        assert not markers
    if mode in {"thread", "encrypted"}:
        assert receipt["thread_id"] == attachment["m.relates_to"]["event_id"] == root
    else:
        assert receipt["thread_id"] is None
        assert "m.relates_to" not in attachment


@pytest.mark.parametrize("recipient", [None, "general"])
async def test_media_root_gets_origin_before_any_recipient_dispatch(
    server: ThreadLinksMatrix,
    tmp_path: Path,
    recipient: str | None,
) -> None:
    """A media-only start links the actual first file; a recipient dispatch doesn't get a second edge."""
    work = server.context.room_id
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    ctx = _register_sample_file(server, tmp_path)
    with tool_runtime_context(ctx):
        result = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                new_thread=True,
                attachments=["att_sample"],
                recipient=recipient,
            ),
        )
    assert result["status"] == "ok", result
    (attachment,) = result["attachment_event_ids"]
    assert attachment == result["thread_id"]
    first = server.attempts[0][2]
    assert first["msgtype"] == "m.file"
    assert first["io.mindroom.origin"] == {"v": 1, "thread_id": "$planning", "event_id": "$suggestion"}
    if recipient is not None:
        second = server.attempts[1][2]
        assert "io.mindroom.origin" not in second
        assert second["m.relates_to"]["event_id"] == attachment
        assert second["m.mentions"]["user_ids"]
    assert (await server.tool())["links"][0]["evidence"] == [
        {
            "kind": "started",
            "direction": "out",
            "here_event_id": "$suggestion",
            "there_event_id": attachment,
        },
    ]


@pytest.mark.parametrize("target", ["$planning", "room", "$alternate", "wider-target", "encrypted-target"])
async def test_send_origin_is_scoped_to_permitted_branch(server: ThreadLinksMatrix, target: str) -> None:
    """Timeline and same-thread sends get none; an unavailable trigger uses the root, not the latest reply."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$alternate")
    await server.message(work, "$latest", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    args = {"thread_id": target}
    if target.endswith("-target"):
        args = {"thread_id": "$notes", "room_id": notes}
        if target == "wider-target":
            server.rooms[notes].add_member("@elsewhere:example.org", "Elsewhere", None)
        else:
            server.rooms[notes].encrypted = True
            server.context.client.olm = Mock()
    with tool_runtime_context(server.context):
        result = json.loads(await MatrixMessageTools().matrix_message(action="send", message="memo", **args))
    assert result["status"] == "ok", result
    [(room_id, message_type, content)] = server.attempts
    assert room_id == args.get("room_id", work)
    assert message_type == "m.room.message"
    if target == "$alternate":
        assert content["io.mindroom.origin"] == {"v": 1, "thread_id": "$planning", "event_id": "$planning"}
    else:
        assert "io.mindroom.origin" not in content


async def test_start_is_listed_before_sync_echo_even_with_only_a_point_read(server: ThreadLinksMatrix) -> None:
    """Live discovery gets a chance before busy edited history consumes the room budget."""
    work = server.context.room_id
    await server.message(work, "$planning")
    for i in range(21):
        event_id = f"$older-{i}"
        await server.message(work, event_id)
        await server.message(
            work,
            f"$edit-{i}",
            "* No link",
            **{
                "m.relates_to": {"rel_type": "m.replace", "event_id": event_id},
                "m.new_content": {"msgtype": "m.text", "body": "No link"},
            },
        )

    async def slow_point_reads(response_class: type, method: str, path: str, *, response_data: tuple[str]) -> object:
        if "/event/" in path and "older-" in path:
            await asyncio.sleep(0.1)
        return await server.send_http(response_class, method, path, response_data=response_data)

    server.echo_sends = False
    with tool_runtime_context(server.context):
        result = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="a branch", new_thread=True),
        )
    assert result["status"] == "ok"
    root = result["thread_id"]
    with patch.object(server.context.client, "_send", AsyncMock(side_effect=slow_point_reads)):
        assert (await server.tool())["links"][0]["thread_id"] == root
    server.hidden_history_events.add(root)
    assert (await server.tool(thread_id=root))["links"][0]["evidence"][0]["kind"] == "started"


@pytest.mark.parametrize(
    "change",
    ["source-redacted", "destination-redacted", "audience-changed", "destination-encrypted", "denials"],
)
async def test_retry_revalidates_marker_and_preserves_original_denials(server: ThreadLinksMatrix, change: str) -> None:
    """An undelivered marker may be retried only with fresh proofs and at least the original denials."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    server.fail_room = work
    original = TurnRestrictions(frozenset({"slack:write"}))
    with tool_runtime_context(replace(server.context, turn_restrictions=original)):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=notes,
                thread_id="$notes",
                message="memo",
                idempotency_key="recheck",
            ),
        )
    assert first["status"] == "ok"
    assert len(server.attempts) == 2
    server.fail_room = None
    if change == "audience-changed":
        server.rooms[notes].add_member("@only-notes:example.org", "Only in notes", None)
    if change == "destination-encrypted":
        server.rooms[notes].encrypted = True
    if change.endswith("-redacted"):
        room_id, event_id = (work, "$suggestion") if change == "source-redacted" else (notes, first["event_id"])
        await server.ingest(
            {
                "type": "m.room.redaction",
                "room_id": room_id,
                "event_id": "$redaction",
                "sender": "@casey:example.org",
                "redacts": event_id,
                "content": {},
            },
        )
    current = TurnRestrictions(frozenset({"automation:write"}))
    with tool_runtime_context(replace(server.context, turn_restrictions=current)):
        replay = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=notes, idempotency_key="recheck"),
        )
    assert replay == first
    if change == "denials":
        assert len(server.attempts) == 3
        assert server.attempts[-1][2][TURN_RESTRICTIONS_KEY] == {"denied": ["automation:write", "slack:write"]}
    else:
        assert len(server.attempts) == 2


async def test_keyed_send_omits_encrypted_pairing_from_pending_and_completed_receipt(server: ThreadLinksMatrix) -> None:
    """The pre-send intent and the completed receipt do not serialize the private association."""
    work, notes = server.rooms
    server.rooms[work].encrypted = server.rooms[notes].encrypted = True
    server.context.client.olm = Mock()
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    server.lost_type = "m.room.message"
    ledger_root = server.context.runtime_paths.control_state_root
    assert ledger_root is not None
    with tool_runtime_context(server.context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=notes,
                thread_id="$notes",
                message="memo",
                idempotency_key="encrypted",
            ),
        )
        assert first["status"] == "error"
        (ledger,) = (ledger_root / "matrix_message_sends").glob("*.json")
        pending = ledger.read_text()
        replay = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=notes, idempotency_key="encrypted"),
        )
    assert replay["status"] == "ok"
    assert len(server.transactions) == 1
    for document in (pending, ledger.read_text()):
        for secret in (work, "$planning", "$suggestion", "remote_origin", "io.mindroom.origin"):
            assert secret not in document
    assert all(kind == "m.room.message" and "io.mindroom.origin" not in body for _, kind, body in server.attempts)


@pytest.mark.parametrize("target", ["local", "local-large", "remote", "old-destination"])
async def test_pending_send_rechecks_origin_before_first_delivery(server: ThreadLinksMatrix, target: str) -> None:
    """A persisted intent does not grant a later send authority to publish its origin."""
    work, notes = server.rooms
    room_id = work if target.startswith("local") else notes
    body = "b" * 80_000 if target == "local-large" else "memo"
    if target == "old-destination":
        await server.message(notes, "$notes")
    destination = {"thread_id": "$notes"} if target == "old-destination" else {"new_thread": True}
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    with (
        tool_runtime_context(server.context),
        patch.object(
            server.context.client,
            "room_send",
            new=AsyncMock(return_value=nio.RoomSendError("Unavailable", "M_UNKNOWN")),
        ) as rejected_send,
    ):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=room_id,
                message=body,
                idempotency_key="pending",
                **destination,
            ),
        )
    assert first["status"] == "error"
    assert rejected_send.await_args is not None
    frozen = rejected_send.await_args.kwargs
    assert ORIGIN_KEY in frozen["content"]
    assert not server.transactions

    if target == "old-destination":
        _make_destination_root_invisible(server, server.context.requester_id)
    else:
        # The source became encrypted; existing clear roots are still readable.
        server.rooms[work].encrypted = True
        server.context.client.olm = Mock()
    with tool_runtime_context(server.context):
        retry = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=room_id, idempotency_key="pending"),
        )
        replay = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=room_id, idempotency_key="pending"),
        )
    assert retry["status"] == "ok"
    assert replay == retry
    assert server.transactions == {frozen["tx_id"]: retry["event_id"]}
    [(_, kind, sent)] = server.attempts
    assert kind == "m.room.message"
    assert sent["body"] == frozen["content"]["body"]
    assert ORIGIN_KEY not in sent
    if target == "local-large":
        upload = cast("AsyncMock", server.context.client.upload)
        upload.assert_awaited_once()
        assert sent["file"] == frozen["content"]["file"]
        assert sent["io.mindroom.long_text"] == frozen["content"]["io.mindroom.long_text"]
        file = sent["file"]
        encrypted = upload.call_args.kwargs["data_provider"](None, None).read()
        hydrated = json.loads(decrypt_attachment(encrypted, file["key"]["k"], file["hashes"]["sha256"], file["iv"]))
        assert hydrated["body"] == body
        assert ORIGIN_KEY not in hydrated


def _make_destination_root_invisible(server: ThreadLinksMatrix, late_member: str) -> None:
    work, notes = server.rooms
    server.rooms[notes].history_visibility = "joined"
    state = room_state_from_room(server.rooms[notes])
    next(event for event in state.events if event.get("state_key") == late_member)["origin_server_ts"] = 95
    server.events[notes, "$notes"]["origin_server_ts"] = 90
    cast("AsyncMock", server.context.client.room_get_state).side_effect = lambda room_id: (
        state if room_id == notes else room_state_from_room(server.rooms[work])
    )


@pytest.mark.parametrize("key", [None, "joined-history"])
@pytest.mark.parametrize("blocked_for", ["requester", "audience"])
async def test_send_to_inaccessible_old_destination_root_has_no_origin(
    server: ThreadLinksMatrix,
    key: str | None,
    blocked_for: str,
) -> None:
    """The source is visible to both audiences, but the destination's existing root is not."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    late = server.context.requester_id if blocked_for == "requester" else "@late:example.org"
    if blocked_for == "audience":
        for room in server.rooms.values():
            room.add_member(late, "Late", None)
    _make_destination_root_invisible(server, late)
    with tool_runtime_context(server.context):
        receipt = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=notes,
                thread_id="$notes",
                message="memo",
                idempotency_key=key,
            ),
        )
        assert receipt["status"] == "ok", receipt
        if key is not None:
            retry = await MatrixMessageTools().matrix_message(action="send", room_id=notes, idempotency_key=key)
            assert json.loads(retry) == receipt
    assert receipt["thread_id"] == "$notes"
    [(room_id, kind, sent)] = server.attempts
    assert (room_id, kind, sent["body"]) == (notes, "m.room.message", "memo")
    assert ORIGIN_KEY not in sent


async def test_first_marker_rechecks_destination_root_after_ack(server: ThreadLinksMatrix) -> None:
    """Delivery can succeed while a destination root becomes unavailable to the audience."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")

    async def send_then_change_history(**kwargs: Any) -> object:  # noqa: ANN401
        response = await server.send_event(**kwargs)
        if kwargs["message_type"] == "m.room.message":
            _make_destination_root_invisible(server, server.context.requester_id)
        return response

    cast("AsyncMock", server.context.client.room_send).side_effect = send_then_change_history
    with tool_runtime_context(server.context):
        receipt = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=notes,
                thread_id="$notes",
                message="memo",
                idempotency_key="first-marker",
            ),
        )
        retry = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=notes, idempotency_key="first-marker"),
        )
    assert receipt["status"] == "ok", receipt
    assert retry == receipt
    [(_, kind, sent)] = server.attempts
    assert kind == "m.room.message"
    assert ORIGIN_KEY in sent
