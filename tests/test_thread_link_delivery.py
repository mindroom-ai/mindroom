"""Linking is a post-delivery part of matrix_message, not message metadata."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.attachments.storage import register_local_attachment
from mindroom.constants import TURN_RESTRICTIONS_KEY
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.file_locks import file_lock_is_held
from mindroom.message_target import MessageTarget
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_restrictions import TurnRestrictions
from tests.support.thread_links import encrypted_server as encrypted_server  # noqa: PLC0414
from tests.support.thread_links import server as server  # noqa: PLC0414
from tests.test_matrix_agent_discovery import context as context  # noqa: PLC0414

if TYPE_CHECKING:
    from pathlib import Path

    from tests.support.thread_links import ThreadLinksMatrix

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]
_MARKER = "io.mindroom.thread.link"


async def _message(server: ThreadLinksMatrix, **args: Any) -> dict[str, Any]:  # noqa: ANN401
    with tool_runtime_context(server.context):
        return json.loads(await MatrixMessageTools().matrix_message(**args))


@pytest.mark.parametrize("destination", ["same-room", "different-members", "world-readable"])
@pytest.mark.parametrize("new_thread", [False, True])
async def test_successful_sends_share_the_tool_pair_and_can_be_unlinked(
    server: ThreadLinksMatrix,
    destination: str,
    new_thread: bool,
) -> None:
    """A send creates the same silent, deduplicated pair that the tool reads and removes."""
    work, notes = server.rooms
    dest = work if destination == "same-room" else notes
    if dest == notes:
        server.add_distinct_members()
    if destination == "world-readable":
        server.rooms[dest].history_visibility = "world_readable"
    await server.message(work, "$planning")
    await server.message(dest, "$notes")
    server.context = replace(server.context, turn_restrictions=TurnRestrictions(frozenset({"slack_write"})))
    result = await _message(
        server,
        action="send",
        room_id=dest,
        new_thread=new_thread,
        thread_id=None if new_thread else "$notes",
        message="Continue here",
    )
    assert result["status"] == "ok", result
    root = result["event_id"] if new_thread else "$notes"
    assert result["thread_id"] == root
    (room, kind, outgoing), *markers = server.attempts
    assert (room, kind) == (dest, "m.room.message")
    assert "io.mindroom.origin" not in outgoing
    assert [(room, kind) for room, kind, _ in markers] == [(work, _MARKER), (dest, _MARKER)]
    first, second = [content for _, _, content in markers]
    assert first["id"] == second["id"]
    stamp = server.fixture["restrictionStamp"]["content"]
    for half, local_root, peer_room, peer_root in ((first, "$planning", dest, root), (second, root, work, "$planning")):
        assert half == {
            **stamp,
            "id": first["id"],
            "peer_room_id": peer_room,
            "peer_thread_id": peer_root,
            "m.relates_to": {"rel_type": "m.reference", "event_id": local_root},
            TURN_RESTRICTIONS_KEY: outgoing[TURN_RESTRICTIONS_KEY],
        }
    assert (await server.tool())["links"] == [{"room_id": dest, "thread_id": root}]
    assert not (await server.tool("link", room_id=dest, thread_id=root))["changed"]
    assert (await _message(server, action="send", room_id=dest, thread_id=root, message="Update"))["status"] == "ok"
    assert sum(kind == _MARKER for _, kind, _ in server.attempts) == 2
    assert (await server.tool("unlink", room_id=dest, thread_id=root))["changed"]
    assert (await server.tool())["links"] == []


async def test_encrypted_send_automatically_links_threads(encrypted_server: ThreadLinksMatrix) -> None:
    """Link the encrypted root acknowledged by matrix_message without a separate tool call."""
    server = encrypted_server
    work, notes = server.rooms
    for room in (work, notes):
        server.encrypt_room(room)
    await server.message(work, "$planning")
    result = await _message(server, action="send", room_id=notes, new_thread=True, message="Continue here")
    assert result["status"] == "ok", result
    assert [(room, kind) for room, kind, _ in server.attempts] == [
        (notes, "m.room.encrypted"),
        (work, "m.room.encrypted"),
        (notes, "m.room.encrypted"),
    ]
    assert (await server.tool())["links"] == [{"room_id": notes, "thread_id": result["event_id"]}]


@pytest.mark.parametrize("scenario", ["timeline", "ordinary-reply", "source-timeline", "not-a-root"])
async def test_sends_without_two_authorized_distinct_roots_do_not_link(
    server: ThreadLinksMatrix,
    scenario: str,
) -> None:
    """Ordinary delivery does not imply authorization to create or publish a pair."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    dest, target = notes, "$notes"
    if scenario == "timeline":
        target = "room"
    elif scenario == "ordinary-reply":
        dest, target = work, "$planning"
    elif scenario == "source-timeline":
        server.context = replace(server.context, target=MessageTarget.resolve(work, None, None))
    elif scenario == "not-a-root":
        server.context = replace(server.context, target=MessageTarget.resolve(work, "$missing", None))
    result = await _message(server, action="send", room_id=dest, thread_id=target, message="Allowed message")
    assert result["status"] == "ok", result
    assert [kind for _, kind, _ in server.attempts] == ["m.room.message"]


@pytest.mark.parametrize("mode", ["linked", "marker-error", "lost-ack"])
async def test_keyed_send_does_not_repair_link_on_replay(server: ThreadLinksMatrix, mode: str) -> None:
    """Replay cannot retarget the message or recreate missing, failed, or removed markers."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    if mode == "marker-error":
        server.fail_room = notes
    elif mode == "lost-ack":
        server.lost_type = "m.room.message"
    first = await _message(
        server,
        action="send",
        room_id=notes,
        new_thread=True,
        message="The original",
        idempotency_key="one",
    )
    assert first["status"] == ("error" if mode == "lost-ack" else "ok"), first
    if mode == "linked":
        assert (await server.tool("unlink", room_id=notes, thread_id=first["thread_id"]))["changed"]
    assert (await server.tool())["links"] == []
    attempts = server.attempts.copy()
    server.fail_room = None
    replay = await _message(
        server,
        action="send",
        room_id=notes,
        thread_id="$notes",
        message="Do not retarget",
        idempotency_key="one",
    )
    assert replay["status"] == "ok", replay
    assert server.attempts == (attempts + attempts[:1] if mode == "lost-ack" else attempts)
    assert replay["event_id"] == replay["thread_id"]
    assert server.events[notes, replay["event_id"]]["content"]["body"] == "The original"
    assert (await server.tool())["links"] == []


async def test_keyed_send_releases_receipt_lock_before_link_writes(
    server: ThreadLinksMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional marker transport cannot hold up other sends to the same room."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    root = server.context.runtime_paths.control_state_root
    assert root is not None
    lock_held_during_markers: list[bool] = []

    async def observe_send(**kwargs: Any) -> object:  # noqa: ANN401
        if kwargs["message_type"] == _MARKER:
            (lock_path,) = (root / "matrix_message_sends").glob("*.lock")
            lock_held_during_markers.append(file_lock_is_held(lock_path))
        return await server.send_event(**kwargs)

    monkeypatch.setattr(server.context.client, "room_send", observe_send)
    result = await _message(
        server,
        action="send",
        room_id=notes,
        new_thread=True,
        message="Continue here",
        idempotency_key="one",
    )
    assert result["status"] == "ok", result
    assert lock_held_during_markers == [False, False]


@pytest.mark.parametrize("mode", ["new-root", "existing", "failed-file"])
async def test_attachment_sends_link_after_success_only(server: ThreadLinksMatrix, tmp_path: Path, mode: str) -> None:
    """File-only sends can establish a thread, but partial message delivery does not link."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    sample = tmp_path / "sample.txt"
    sample.write_text("File content")
    record = register_local_attachment(tmp_path, sample, kind="file")
    assert record is not None
    server.context = replace(server.context, storage_path=tmp_path, attachment_ids=(record.attachment_id,))
    server.fail_type = "m.file" if mode == "failed-file" else None
    result = await _message(
        server,
        action="send",
        room_id=notes,
        new_thread=mode != "existing",
        thread_id="$notes" if mode == "existing" else None,
        message="Text before the failed file" if mode == "failed-file" else None,
        attachments=[record.attachment_id],
    )
    if mode == "failed-file":
        assert result["status"] == "error"
        assert result["event_id"] is not None
        assert (await server.tool())["links"] == []
        assert not any(kind == _MARKER for _, kind, _ in server.attempts)
    else:
        assert result["status"] == "ok", result
        root = result["event_id"] if mode == "new-root" else "$notes"
        assert (await server.tool())["links"] == [{"room_id": notes, "thread_id": root}]
        assert [kind for _, kind, _ in server.attempts] == ["m.room.message", _MARKER, _MARKER]


@pytest.mark.parametrize("action", ["edit", "react"])
async def test_edit_and_react_in_a_distinct_thread_do_not_link(server: ThreadLinksMatrix, action: str) -> None:
    """Non-send operations do not pair threads even when they modify a distinct thread."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    await server.ingest(
        {
            "room_id": notes,
            "event_id": "$previous",
            "type": "m.room.message",
            "sender": server.context.client.user_id,
            "content": {
                "msgtype": "m.text",
                "body": "An earlier message",
                "m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"},
            },
        },
    )
    result = await _message(
        server,
        action=action,
        room_id=notes,
        thread_id="$notes",
        event_id="$previous",
        message="An update",
    )
    assert result["status"] == "ok", result
    assert all(kind != _MARKER for _, kind, _ in server.attempts)
