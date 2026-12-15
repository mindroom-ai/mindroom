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
from mindroom.custom_tools import matrix_message_idempotency as durable
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.matrix_voice_message import MatrixVoiceMessageTools
from mindroom.matrix import large_messages
from mindroom.matrix.client_delivery import send_frozen_outcome
from mindroom.matrix.thread_links import ORIGIN_KEY, LocalOrigin
from mindroom.matrix.voice_message import PreparedVoiceAudio
from mindroom.matrix_content_keys import THREAD_SUMMARY_CONTENT_KEY
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_restrictions import TurnRestrictions
from tests.matrix_state_helpers import room_state_from_room
from tests.support.thread_links import server as server  # noqa: PLC0414
from tests.test_matrix_agent_discovery import context as context  # noqa: PLC0414

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.matrix.client_delivery import MatrixSendOutcome
    from mindroom.matrix.provenance import FrozenContent
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.support.thread_links import ThreadLinksMatrix

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]


def _ledger_path(server: ThreadLinksMatrix) -> Path:
    root = server.context.runtime_paths.control_state_root
    assert root is not None
    (ledger,) = (root / "matrix_message_sends").glob("*.json")
    return ledger


@pytest.mark.parametrize("speech_fails", [False, True])
async def test_cross_thread_voice_companion_does_not_create_an_origin(
    server: ThreadLinksMatrix,
    speech_fails: bool,
) -> None:
    """The voice sibling sends its companion normally and never links it to the originating thread."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    tool = MatrixVoiceMessageTools(base_url="http://localhost", response_format="opus")
    audio = PreparedVoiceAudio(b"voice", "audio/ogg", None, None)
    with (
        tool_runtime_context(server.context),
        patch.object(
            tool,
            "_speech_audio",
            new=AsyncMock(return_value=audio.audio_bytes, side_effect=RuntimeError if speech_fails else None),
        ),
        patch(
            "mindroom.custom_tools.matrix_voice_message.prepare_voice_audio_bytes",
            new=AsyncMock(return_value=audio),
        ),
    ):
        result = json.loads(
            await tool.matrix_voice_message(
                "Spoken",
                room_id=notes,
                thread_id="$notes",
                companion_message="Transcript",
            ),
        )
    assert result["status"] == ("error" if speech_fails else "ok"), result
    msgtypes = ["m.text"] if speech_fails else ["m.text", "m.audio"]
    assert [(room_id, event_type, content.get("msgtype")) for room_id, event_type, content in server.attempts] == [
        (notes, "m.room.message", msgtype) for msgtype in msgtypes
    ]
    for _, _, content in server.attempts:
        assert ORIGIN_KEY not in content
        assert content["m.relates_to"]["event_id"] == "$notes"
    if not speech_fails:
        assert server.attempts[-1][2]["m.relates_to"]["m.in_reply_to"]["event_id"] == result["companion_event_id"]


@pytest.mark.parametrize("remote", [False, True])
async def test_keyed_origin_does_not_enter_v1_receipts(server: ThreadLinksMatrix, remote: bool) -> None:
    """Both v1 states remain strict-reader compatible after a linked send loses its acknowledgement."""
    work, notes = server.rooms
    room_id = notes if remote else work
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    server.lost_type = "m.room.message"
    v1_fields = {
        "payload",
        "transaction_id",
        "sender_id",
        "device_id",
        "recipient",
        "recipient_user_id",
        "thread_id",
        "starts_thread",
        "event_id",
        "completed_at",
    }
    with tool_runtime_context(server.context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=room_id,
                message="work here",
                new_thread=True,
                idempotency_key="origin",
            ),
        )
        assert first["status"] == "error"
        ledger = _ledger_path(server)
        pending = json.loads(ledger.read_text())
        assert pending.keys() == {"version", "scope", "sends"}
        assert pending["version"] == 1
        [(key, intent)] = pending["sends"].items()
        assert intent.keys() == v1_fields
        assert intent["event_id"] is intent["completed_at"] is None
        [(sent_room, kind, sent)] = server.attempts
        assert (sent_room, kind) == (room_id, "m.room.message")
        origin = sent[ORIGIN_KEY]
        if remote:
            assert origin.keys() == {"v", "id"}
        else:
            assert origin == server.fixture["sameRoomOrigin"]["content"][ORIGIN_KEY]
        assert intent["payload"] == {name: value for name, value in sent.items() if name != ORIGIN_KEY}

        retry = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=room_id, idempotency_key="origin"),
        )
    assert retry["status"] == "ok", retry
    assert server.transactions == {intent["transaction_id"]: retry["event_id"]}
    assert server.events[room_id, retry["event_id"]]["content"][ORIGIN_KEY] == origin
    assert len(server.attempts) == 2
    assert server.attempts[1] == (room_id, "m.room.message", intent["payload"])
    completed = json.loads(ledger.read_text())
    assert completed.keys() == pending.keys()
    assert completed["version"] == 1
    [receipt] = completed["sends"].values()
    assert completed["sends"].keys() == {key}
    assert receipt.keys() == v1_fields
    assert receipt["transaction_id"] == intent["transaction_id"]
    assert receipt["event_id"] == retry["event_id"]
    assert receipt["payload"] is None
    assert receipt["completed_at"] > 0
    if remote:
        assert (await server.tool())["links"] == []


@pytest.mark.parametrize("remote", [False, True])
async def test_keyed_origin_does_not_use_ledger_capacity(
    server: ThreadLinksMatrix,
    monkeypatch: pytest.MonkeyPatch,
    remote: bool,
) -> None:
    """A link fits when a second ordinary intent and its receipt reserve exactly fill the store."""
    work, notes = server.rooms
    room_id = notes if remote else work
    server.lost_type = "m.room.message"
    with tool_runtime_context(server.context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=room_id,
                new_thread=True,
                message="memo",
                idempotency_key="without-origin",
            ),
        )
        assert first["status"] == "error"
        assert ORIGIN_KEY not in server.attempts[0][2]
        ledger = json.loads(_ledger_path(server).read_text())
        [plain] = ledger["sends"].values()
        # A second digest and transaction ID have the same lengths as the first.
        ledger["sends"]["0" * 64] = plain
        limit = len(json.dumps(ledger).encode()) + 2 * durable._RECEIPT_RESERVE_BYTES
        monkeypatch.setattr(durable, "_MAX_STORE_BYTES", limit)

        await server.message(work, "$planning")
        linked = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=room_id,
                new_thread=True,
                message="memo",
                idempotency_key="with-origin",
            ),
        )
    assert linked["status"] == "ok", linked
    assert ORIGIN_KEY in server.attempts[1][2]


async def test_keyed_origin_never_pushes_the_message_into_a_sidecar(
    server: ThreadLinksMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first attempt uses the already-sized envelope and omits an origin that would exceed it."""
    with tool_runtime_context(server.context):
        ordinary = await MatrixMessageTools().matrix_message(action="send", new_thread=True, message="memo")
        assert json.loads(ordinary)["status"] == "ok"
        [plain] = server.attempts
        monkeypatch.setattr(large_messages, "_NORMAL_MESSAGE_LIMIT", large_messages.calculate_event_size(plain[2]))
        await server.message(server.context.room_id, "$planning")
        keyed = await MatrixMessageTools().matrix_message(
            action="send",
            new_thread=True,
            message="memo",
            idempotency_key="full-envelope",
        )
    assert json.loads(keyed)["status"] == "ok"
    assert server.attempts == [plain, plain]
    cast("AsyncMock", server.context.client.upload).assert_not_awaited()


@pytest.mark.parametrize("marker_accepted", [False, True])
async def test_remote_marker_failure_does_not_change_the_receipt_or_retry_marker(
    server: ThreadLinksMatrix,
    marker_accepted: bool,
) -> None:
    """A rejected marker is not repaired, and a lost marker acknowledgement does not change the send receipt."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    if marker_accepted:
        server.lost_type = "io.mindroom.thread.link"
    else:
        server.fail_room = work
    original = TurnRestrictions(frozenset({"slack:write"}))
    with tool_runtime_context(replace(server.context, turn_restrictions=original)):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=notes,
                thread_id="$notes",
                message="memo",
                idempotency_key="cross-room",
            ),
        )
    server.fail_room = None
    with tool_runtime_context(server.context):
        second = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=notes, idempotency_key="cross-room"),
        )
    assert first["status"] == "ok"
    assert first == second
    sent, marker = server.attempts
    assert sent[2][ORIGIN_KEY] == {"v": 1, "id": marker[2]["id"]}
    assert marker[0] == work
    assert marker[2]["event_id"] == "$suggestion"
    assert "$notes" not in json.dumps(marker[2])
    assert "$planning" not in json.dumps(sent[2])
    assert marker[2][TURN_RESTRICTIONS_KEY] == {"denied": ["slack:write"]}
    links = (await server.tool())["links"]
    if marker_accepted:
        assert len(server.transactions) == 2
        assert links[0]["evidence"][0]["kind"] == "sent"
    else:
        assert len(server.transactions) == 1
        assert links == []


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


@pytest.mark.parametrize(
    ("recipient", "file_count", "fail_followup"),
    [(None, 1, False), ("general", 1, False), (None, 2, False), ("general", 2, True)],
)
async def test_media_root_gets_origin_before_any_recipient_dispatch(
    server: ThreadLinksMatrix,
    tmp_path: Path,
    recipient: str | None,
    file_count: int,
    fail_followup: bool,
) -> None:
    """Only the first file carries the origin, even when the next file fails before dispatch or title."""
    work = server.context.room_id
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    ctx = _register_sample_file(server, tmp_path)

    async def reject_reply(**kwargs: Any) -> object:  # noqa: ANN401 - Matrix transport fixture.
        if "m.relates_to" in kwargs["content"]:
            return nio.RoomSendError("Unavailable", "M_UNKNOWN")
        return await server.send_event(**kwargs)

    if fail_followup:
        cast("AsyncMock", ctx.client.room_send).side_effect = reject_reply
    with tool_runtime_context(ctx):
        result = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                new_thread=True,
                attachments=["att_sample"] * file_count,
                recipient=recipient,
                title="Follow up",
            ),
        )
    attempts = [call.kwargs["content"] for call in cast("AsyncMock", ctx.client.room_send).await_args_list]
    first, *rest = attempts
    root = result["thread_id"]
    assert result["attachment_event_ids"][0] == root
    assert first["msgtype"] == "m.file"
    assert first[ORIGIN_KEY] == {"v": 1, "thread_id": "$planning", "event_id": "$suggestion"}
    if file_count == 2:
        second, *rest = rest
        assert second["m.relates_to"]["event_id"] == root
    assert all(ORIGIN_KEY not in event for event in attempts[1:])
    if fail_followup:
        assert result["status"] == "error", result
        assert result["attachment_event_ids"] == [root]
        assert not rest  # No dispatch or initial title after a failed file.
    else:
        assert result["status"] == "ok", result
        assert len(result["attachment_event_ids"]) == file_count
        followup = result["attachment_event_ids"][-1]
        if recipient is None:
            (notice,) = rest
        else:
            dispatch, notice = rest
            assert dispatch["m.relates_to"]["event_id"] == root
            assert dispatch["m.relates_to"]["m.in_reply_to"] == {"event_id": followup}
            assert dispatch["m.mentions"]["user_ids"]
        latest = followup if recipient is None else result["event_id"]
        assert notice["m.relates_to"]["m.in_reply_to"] == {"event_id": latest}
        assert notice[THREAD_SUMMARY_CONTENT_KEY]["message_count"] == len(attempts) - 1
    assert (await server.tool())["links"][0]["evidence"] == [
        {
            "kind": "started",
            "direction": "out",
            "here_event_id": "$suggestion",
            "there_event_id": root,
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


@pytest.mark.parametrize("policy_ts", [None, 99, 100, 101], ids=["default", "older", "same-ms", "newer"])
async def test_same_room_links_cannot_publish_a_pre_shared_thread_id(
    server: ThreadLinksMatrix,
    policy_ts: int | None,
) -> None:
    """The current members can see the old root, but future readers of a shared marker or send might not."""
    work = server.context.room_id
    await server.message(work, "$planning")  # The fixture's first timestamp is 100, after all joins.
    await server.message(work, "$other")
    await server.message(work, "$newer")
    if policy_ts is not None:
        state = room_state_from_room(server.rooms[work])
        state.events.append(
            {
                "type": "m.room.history_visibility",
                "state_key": "",
                "origin_server_ts": policy_ts,
                "content": {"history_visibility": "shared"},
            },
        )
        server.state_overrides[work] = state

    linked = await server.tool("link", thread_id="$newer")
    listed = await server.tool("list", thread_id="$newer")
    with tool_runtime_context(server.context):
        sent = json.loads(await MatrixMessageTools().matrix_message(action="send", thread_id="$newer", message="memo"))
    assert sent["status"] == "ok", sent
    allowed = policy_ts is None or policy_ts < 100
    assert (linked["status"], bool(listed.get("links")), ORIGIN_KEY in server.attempts[-1][2]) == (
        "ok" if allowed else "error",
        allowed,
        allowed,
    )
    assert len(server.attempts) == (3 if allowed else 1)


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


async def test_keyed_send_omits_encrypted_pairing_from_pending_and_completed_receipt(server: ThreadLinksMatrix) -> None:
    """The pre-send intent and the completed receipt do not serialize the private association."""
    work, notes = server.rooms
    server.rooms[work].encrypted = server.rooms[notes].encrypted = True
    server.context.client.olm = Mock()
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    server.lost_type = "m.room.message"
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
        ledger = _ledger_path(server)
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
async def test_retry_delivers_the_pending_payload_without_origin(server: ThreadLinksMatrix, target: str) -> None:
    """Retry still delivers the ordinary payload if access to the origin changed after the first attempt."""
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


async def test_keyed_origin_is_dropped_if_encryption_changes_after_freezing(server: ThreadLinksMatrix) -> None:
    """Delivery still succeeds using its reserved transaction, without sending an encrypted origin."""
    work = server.context.room_id
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})

    async def enable_encryption(
        client: nio.AsyncClient,
        room_id: str,
        frozen: FrozenContent,
        *,
        transaction_id: str,
        first_origin: LocalOrigin | str | None = None,
    ) -> MatrixSendOutcome:
        [intent] = json.loads(_ledger_path(server).read_text())["sends"].values()
        assert frozen == intent["payload"]
        assert first_origin == LocalOrigin("$planning", "$suggestion")
        server.rooms[work].encrypted = True
        client.olm = Mock()
        return await send_frozen_outcome(
            client,
            room_id,
            frozen,
            transaction_id=transaction_id,
            first_origin=first_origin,
        )

    with (
        patch.object(durable, "send_frozen_outcome", side_effect=enable_encryption),
        tool_runtime_context(server.context),
    ):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=work,
                new_thread=True,
                message="memo",
                idempotency_key="encryption-race",
            ),
        )
        retry = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=work, idempotency_key="encryption-race"),
        )
    assert first["status"] == "ok"
    assert retry == first
    [(_, _, content)] = server.attempts
    assert list(server.transactions.values()) == [first["event_id"]]
    assert ORIGIN_KEY not in content


def _make_destination_root_invisible(server: ThreadLinksMatrix, late_member: str) -> None:
    _, notes = server.rooms
    server.rooms[notes].history_visibility = "joined"
    state = room_state_from_room(server.rooms[notes])
    next(event for event in state.events if event.get("state_key") == late_member)["origin_server_ts"] = 95
    server.events[notes, "$notes"]["origin_server_ts"] = 90
    server.state_overrides[notes] = state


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


@pytest.mark.parametrize(
    "changed",
    ["destination-root", "destination-encrypted", "message-redacted", "source-redacted"],
)
async def test_first_marker_rechecks_delivery_and_audiences_after_ack(server: ThreadLinksMatrix, changed: str) -> None:
    """Delivery succeeds even if live evidence or audience permission is lost before the marker send."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")

    async def send_then_change_history(**kwargs: Any) -> object:  # noqa: ANN401
        response = await server.send_event(**kwargs)
        if kwargs["message_type"] != "m.room.message":
            return response
        if changed == "destination-root":
            _make_destination_root_invisible(server, server.context.requester_id)
        elif changed == "destination-encrypted":
            server.rooms[notes].encrypted = True
        else:
            assert isinstance(response, nio.RoomSendResponse)
            room_id, event_id = (work, "$planning") if changed == "source-redacted" else (notes, response.event_id)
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
