"""The native toolkit acts as the live requester, only inside the current room."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest

from mindroom import orchestrator
from mindroom.config.main import Config
from mindroom.custom_tools.room_files import RoomFilesTools
from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.matrix.conversation_reads import ConversationReader
from mindroom.matrix.relation_lookup import RelationLookup
from mindroom.message_target import MessageTarget
from mindroom.requester_identity import is_access_checked_requester_id
from mindroom.room_files import operations, store, trash
from mindroom.room_files.models import MAX_MIME_TYPE_BYTES, RoomAccess
from mindroom.tool_system.authoring import tool_mark
from mindroom.tool_system.context_scope import tool_runtime_context
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import ToolRuntimeContext
from tests.access_schema_support import joined_members_response
from tests.room_files.support import ALICE, BOB, OTHER_ROOM, ROOM, blob_path, event, plaintext
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.common import SETTLE_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from pathlib import Path

    import nio


class _LiveClient:
    def __init__(self) -> None:
        self.members = (ALICE, BOB)
        self.state = plaintext()
        self.member_requests: list[str] = []
        self.state_requests: list[str] = []

    async def joined_members(self, room_id: str) -> nio.JoinedMembersResponse:
        self.member_requests.append(room_id)
        return joined_members_response(room_id, *self.members)

    async def room_get_state(self, room_id: str) -> object:
        self.state_requests.append(room_id)
        return self.state if room_id == ROOM else plaintext(room_id)


@pytest.fixture
def context(tmp_path: Path) -> ToolRuntimeContext:
    """Use the real context binding with a controllable Matrix client."""
    paths = test_runtime_paths(tmp_path)
    config = Config.model_validate(
        {"agents": {"helper": {"display_name": "Helper"}}, "authorization": {"aliases": {ALICE: [BOB]}}},
    )
    return ToolRuntimeContext(
        agent_name="helper",
        target=MessageTarget(ROOM, None, None, None, "session"),
        requester_id=ALICE,
        client=_LiveClient(),
        config=config,
        runtime_paths=paths,
        plugins=config_plugins(config, paths),
        conversation_reader=MagicMock(spec=ConversationReader),
        relations=MagicMock(spec=RelationLookup),
    )


def test_tool_definition_offers_only_the_settled_actions() -> None:
    """The toolkit cannot emit host output files, offload, or purge and only reads are safe to replay."""
    toolkit = RoomFilesTools()
    assert toolkit.name == "room_files"
    assert not toolkit.offer_background_after
    assert not toolkit.offer_output_path
    assert not toolkit.allow_output_files
    assert list(toolkit.functions) == [
        "list_room_files",
        "read_room_file",
        "write_room_file",
        "move_room_file",
        "delete_room_file",
        "list_room_file_versions",
        "restore_room_file_version",
    ]
    assert {name for name, func in toolkit.functions.items() if tool_mark(func.__func__).read_only} == {
        "list_room_files",
        "read_room_file",
        "list_room_file_versions",
    }


@pytest.mark.asyncio
async def test_tool_write_to_folder_reports_kind_conflict(context: ToolRuntimeContext) -> None:
    """A path that names an existing folder is never a writable file, even without an ETag."""
    toolkit = RoomFilesTools()
    with tool_runtime_context(context):
        assert json.loads(await toolkit.write_room_file("folder/notes.md", "kept"))["status"] == "ok"
        error = json.loads(await toolkit.write_room_file("folder", "replacement"))
        assert (error["status"], error["code"]) == ("error", "not_a_file")
        assert json.loads(await toolkit.read_room_file("folder/notes.md"))["content"] == "kept"


@pytest.mark.asyncio
async def test_tools_round_trip_requires_etag_and_preserves_versions(context: ToolRuntimeContext) -> None:
    """Agent-created parents, text truncation, moves, revisions and trash all share durable storage."""
    toolkit = RoomFilesTools()
    with tool_runtime_context(context):
        missing = json.loads(await toolkit.write_room_file("team/notes.md", "old", create_parents=False))
        assert missing["code"] == "entry_not_found"
        first = json.loads(await toolkit.write_room_file("Team/Notes.md", "éclair", mime_type="text/markdown"))["entry"]
        assert first["created_by"] == ALICE
        assert first["path"] == "Team/Notes.md"
        assert json.loads(await toolkit.list_room_files(recursive=True, limit=1))["next_cursor"]
        read = json.loads(await toolkit.read_room_file("team/notes.MD", max_chars=2))
        assert (read["encoding"], read["content"], read["truncated"], read["etag"]) == (
            "utf-8",
            "éc",
            True,
            first["etag"],
        )
        stale = json.loads(await toolkit.write_room_file("TEAM/notes.md", "without reading"))
        assert stale["status"] == "error"
        assert stale["code"] == "stale_etag"
        assert (stale["current_etag"], stale["current_version"]) == (first["etag"], 1)
        changed = json.loads(await toolkit.write_room_file("Team/Notes.md", "new", expected_etag=read["etag"]))["entry"]
        restored = json.loads(await toolkit.restore_room_file_version("Team/Notes.md", 1, changed["etag"]))["entry"]
        versions = json.loads(await toolkit.list_room_file_versions("Team/Notes.md", limit=2))
        assert [v["version_number"] for v in versions["versions"]] == [3, 2]
        assert versions["versions"][0]["restored_from_version"] == 1
        assert versions["next_cursor"]
        moved = json.loads(await toolkit.move_room_file("Team/Notes.md", "Notes.md", restored["etag"]))["entry"]
        assert moved["path"] == "Notes.md"
        old = json.loads(await toolkit.read_room_file("Notes.md", version_number=2))
        assert old["content"] == "new"
        deleted = json.loads(await toolkit.delete_room_file("Notes.md", moved["etag"]))
        assert deleted["entry"]["original_path"] == "Notes.md"
        assert json.loads(await toolkit.read_room_file("Notes.md"))["code"] == "entry_not_found"
    assert context.client.member_requests == context.client.state_requests == [ROOM] * 12
    trashed, _ = trash.list_trash(context.runtime_paths.storage_root, RoomAccess(ROOM, ALICE, True, False))
    assert trashed[0].total_bytes == 17


@pytest.mark.asyncio
async def test_headless_startup_purges_expired_toolkit_trash(
    context: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Starting without an API listener still reclaims the toolkit's expired trash and quota."""
    paths = context.runtime_paths
    toolkit = RoomFilesTools()
    expired = store.timestamp_ms() - store.TRASH_RETENTION_MS - 1_000
    with tool_runtime_context(context), monkeypatch.context() as patch:
        created = json.loads(await toolkit.write_room_file("old.txt", "old bytes"))["entry"]
        patch.setattr(store, "timestamp_ms", lambda: expired)
        deleted = json.loads(await toolkit.delete_room_file("old.txt", created["etag"]))
        assert deleted["status"] == "ok"
    blob = blob_path(paths.storage_root, b"old bytes")
    assert blob.exists()
    assert operations.get_room_quota(paths.storage_root, ROOM).used_bytes == len(b"old bytes")

    async def block_matrix(**_kwargs: object) -> None:
        await asyncio.Future()

    monkeypatch.setattr(orchestrator, "wait_for_matrix_homeserver", block_matrix)
    monkeypatch.setattr(orchestrator, "setup_logging", MagicMock())
    api_server = AsyncMock(side_effect=AssertionError("the API listener must remain disabled"))
    monkeypatch.setattr(orchestrator, "_run_api_server", api_server)
    run = asyncio.create_task(orchestrator.main("INFO", paths, api=False))
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            while blob.exists() and not run.done():  # noqa: ASYNC110 - poll cleanup owned by the runtime
                await asyncio.sleep(0.01)
    finally:
        run.cancel()
        with suppress(asyncio.CancelledError):
            await run
    api_server.assert_not_called()
    assert not blob.exists()
    assert operations.get_room_quota(paths.storage_root, ROOM).used_bytes == 0


@pytest.mark.asyncio
async def test_agent_reads_only_its_room_and_never_returns_binary_content(context: ToolRuntimeContext) -> None:
    """The model cannot opt into a different room or receive base64 in place of binary metadata."""
    toolkit = RoomFilesTools()
    root = context.runtime_paths.storage_root
    binary = operations.create_file(root, RoomAccess(ROOM, ALICE, True, False), name="blob", content_bytes=b"\xff\x00")
    operations.create_file(root, RoomAccess(OTHER_ROOM, ALICE, True, False), name="secret", content_bytes=b"elsewhere")
    with tool_runtime_context(context):
        found = json.loads(await toolkit.read_room_file("blob"))
        assert found["encoding"] == "binary"
        assert found["size_bytes"] == 2
        assert found["etag"] == binary.etag
        assert found["version_number"] == 1
        assert "content" not in found
        assert len(found["sha256"]) == 64
        assert json.loads(await toolkit.read_room_file("secret"))["code"] == "entry_not_found"
        assert json.loads(await toolkit.read_room_file("../secret"))["code"] == "invalid_path"
    with tool_runtime_context(replace(context, target=MessageTarget(OTHER_ROOM, None, None, None, "session"))):
        assert json.loads(await toolkit.read_room_file("secret"))["content"] == "elsewhere"
        assert json.loads(await toolkit.read_room_file("blob"))["code"] == "entry_not_found"


@pytest.mark.asyncio
async def test_tool_rejects_oversized_mime_type_without_creating_parents(context: ToolRuntimeContext) -> None:
    """An empty toolkit write shares the metadata limit and rolls back implicit parents."""
    with tool_runtime_context(context):
        response = await RoomFilesTools().write_room_file(
            "new/file.txt",
            "",
            mime_type="text/plain; x=" + "a" * MAX_MIME_TYPE_BYTES,
        )
    assert json.loads(response)["code"] == "invalid_mime_type"
    assert operations.list_entries(context.runtime_paths.storage_root, ROOM) == ([], None)


@pytest.mark.asyncio
async def test_tool_actor_is_a_live_joined_alias_and_uses_its_power(context: ToolRuntimeContext) -> None:
    """Prefer the actual requester when joined, otherwise use a concrete equivalent joined MXID."""
    toolkit = RoomFilesTools()
    with tool_runtime_context(context):
        context.client.state = plaintext(power={"events_default": 1, "users": {BOB: 2}})
        denied = json.loads(await toolkit.write_room_file("joined-but-muted", "no"))
        assert denied["code"] == "write_forbidden"
        context.client.members = (BOB,)
        allowed = json.loads(await toolkit.write_room_file("via-alias", "ok"))
        assert allowed["entry"]["created_by"] == BOB
        context.client.members = ()
        assert json.loads(await toolkit.list_room_files())["code"] == "not_joined"


@pytest.mark.asyncio
async def test_tool_denies_revoked_alias_in_retained_context(context: ToolRuntimeContext) -> None:
    """A retained turn cannot read or write through a formerly equivalent joined account."""
    toolkit = RoomFilesTools()
    context.client.members = (BOB,)
    context.client.state = plaintext(power={"events_default": 1, "users": {BOB: 50}})
    live_config = context.config
    with tool_runtime_context(replace(context, config_provider=lambda: live_config)):
        created = json.loads(await toolkit.write_room_file("notes", "original"))["entry"]
        assert created["created_by"] == BOB
        live_config = Config.model_validate({"agents": {"helper": {"display_name": "Helper"}}})
        read = json.loads(await toolkit.read_room_file("notes"))
        write = json.loads(await toolkit.write_room_file("notes", "changed", expected_etag=created["etag"]))
        assert (read.get("code"), write.get("code")) == ("not_joined", "not_joined")
    _, _, content = operations.read_file_bytes(context.runtime_paths.storage_root, ROOM, created["entry_id"])
    assert content == b"original"


@pytest.mark.asyncio
async def test_tool_refuses_unverified_or_missing_context_even_with_power(context: ToolRuntimeContext) -> None:
    """An unverified configured agent ID cannot use its own room authority as requester."""
    toolkit = RoomFilesTools()
    with tool_runtime_context(None):
        assert json.loads(await toolkit.list_room_files())["code"] == "room_access_unavailable"
    with tool_runtime_context(replace(context, client=None)):
        assert json.loads(await toolkit.list_room_files())["code"] == "room_access_unavailable"
    generated = "@mindroom_helper:localhost"
    assert not is_access_checked_requester_id(generated, context.config, context.runtime_paths)
    context.client.members = (generated,)
    context.client.state = plaintext(power={"users": {generated: 100}})
    with tool_runtime_context(replace(context, requester_id=generated)):
        assert json.loads(await toolkit.write_room_file("no", "no"))["code"] == "not_joined"
    assert context.client.member_requests == []
    assert context.client.state_requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lookup", "code"),
    [("joined_members", "room_access_unavailable"), ("room_get_state", "encryption_state_unavailable")],
)
async def test_tool_logs_room_authorization_lookup_failures(
    context: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    lookup: str,
    code: str,
) -> None:
    """Operators get a traceback while the tool still returns the existing structured error."""
    failure = RuntimeError("Room lookup failed")
    monkeypatch.setattr(context.client, lookup, AsyncMock(side_effect=failure))
    with tool_runtime_context(context):
        error = json.loads(await RoomFilesTools().list_room_files())
    assert (error["status"], error["code"]) == ("error", code)
    assert any(
        record.name == "mindroom.custom_tools.room_files"
        and record.levelno == logging.WARNING
        and record.exc_info
        and record.exc_info[1] is failure
        for record in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [False, True])
async def test_tool_uses_the_same_fail_closed_raw_state_gate(context: ToolRuntimeContext, encrypted: bool) -> None:
    """Drops on Matrix transport and a positive encryption event use distinct structured errors."""
    crypto = event("m.room.encryption", {}, "extra") if encrypted else {"type": "m.room.encryption"}
    context.client.state = _RoomStateResponse.from_dict([event("m.room.create", {}), crypto], ROOM)
    with tool_runtime_context(context):
        error = json.loads(await RoomFilesTools().write_room_file("not created", "no"))
    assert error["code"] == ("encrypted_room" if encrypted else "encryption_state_unavailable")
    assert not context.runtime_paths.storage_root.exists()
