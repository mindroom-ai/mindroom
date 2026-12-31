"""Tests for the model-agnostic attachments toolkit."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import json
import os
import stat
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx
import nio
import pytest

from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import AgentSpec
from mindroom.attachments.media import attachment_records_to_media
from mindroom.attachments.storage import format_attachments_prompt, load_attachment, register_local_attachment
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import RETAINED_MEDIA_MAX_BYTES, SKIP_MENTIONS_KEY, resolve_runtime_paths
from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.llm.image_encoding import MAX_IMAGE_SOURCE_BYTES
from mindroom.llm.media import IMAGE_HEADER_BYTES, Video, named_mime_type
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, complete
from mindroom.matrix.client_delivery import MatrixDeliveryFailure, MatrixDeliveryFailureKind
from mindroom.matrix.message_builder import markdown_to_html
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.runtime_media import RuntimeEncryptedMediaAttachment
from mindroom.media_delivery import view_agent_media
from mindroom.message_target import MessageTarget
from mindroom.session_ids import create_session_id
from mindroom.session_storage.store import persist_to
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system import video_snapshots
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import (
    ToolRuntimeContext,
    list_tool_runtime_attachment_ids,
    register_tool_runtime_media_attachment,
    tool_runtime_context,
)
from mindroom.tool_system.tool_function import ToolValue
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, resolve_worker_target
from tests.access_schema_support import with_current_room_member_access
from tests.agent_loop.helpers import collect, context, toolkit
from tests.agent_tool_helpers import toolkit_offers
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.providers.family_support import FAMILIES, sends
from tests.providers.golden_support import Wire, pipeline_provider, streamed_reply
from tests.providers.openai_family_support import openai_family_adapter, video_adapter
from tests.runtime_fixture_helpers import bind_runtime_paths, make_relation_lookup
from tests.support.delivery import delivered_matrix_event, make_latest_thread_event_id_mock, patch_send_file_outcome
from tests.support.video import clip_bytes
from tests.test_media_delivery import image_bytes

if TYPE_CHECKING:
    from mindroom.config.models import FileAccess
    from mindroom.session_storage.store import ConversationStore


def _tool_context(
    tmp_path: Path,
    *,
    attachment_ids: tuple[str, ...] = (),
    fork_parent_scopes: frozenset[tuple[str, str]] = frozenset(),
    process_env: dict[str, str] | None = None,
) -> ToolRuntimeContext:
    client = MagicMock()
    client.rooms = {"!room:localhost": MagicMock()}
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env=process_env or {},
    )
    config = bind_runtime_paths(
        with_current_room_member_access(
            Config(
                agents={"openclaw": AgentConfig(display_name="OpenClaw")},
                authorization={},
            ),
        ),
        runtime_paths,
    )
    conversation_reader = AsyncMock()
    conversation_reader.latest_thread_event_id = make_latest_thread_event_id_mock()
    return make_test_tool_runtime_context(
        agent_name="openclaw",
        target=MessageTarget.resolve(
            room_id="!room:localhost",
            thread_id="$thread:localhost",
            reply_to_event_id=None,
        ),
        requester_id="@user:localhost",
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=conversation_reader,
        storage_path=tmp_path,
        attachment_ids=attachment_ids,
        fork_parent_scopes=fork_parent_scopes,
    )


def _shared_worker_target() -> object:
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="openclaw",
        requester_id="@user:localhost",
        room_id="!room:localhost",
        thread_id="$thread:localhost",
        resolved_thread_id="$thread:localhost",
        session_id="!room:localhost:$thread:localhost",
    )
    return resolve_worker_target("shared", "openclaw", identity)


def _tool_context_with_thread_scope(
    tmp_path: Path,
    *,
    thread_id: str | None,
    resolved_thread_id: str | None,
    attachment_ids: tuple[str, ...] = (),
) -> ToolRuntimeContext:
    """Build a tool context with explicit raw and resolved thread scope values."""
    context = _tool_context(tmp_path, attachment_ids=attachment_ids)
    return dataclasses.replace(
        context,
        target=dataclasses.replace(
            context.target,
            source_thread_id=thread_id,
            resolved_thread_id=resolved_thread_id,
            session_id=create_session_id(context.room_id, resolved_thread_id),
        ),
    )


def test_attachments_tool_hides_send_method_from_exposed_tools() -> None:
    """Attachments tool should expose discovery, registration, and model viewing without send operations."""
    tool = AttachmentTools()
    exposed = {method.__name__ for method in tool.functions.values()}
    assert exposed == {"attachment", "view_file"}
    assert not hasattr(tool, "send_attachments")


@pytest.mark.asyncio
async def test_attachments_tool_lists_context_attachments(tmp_path: Path) -> None:
    """Tool should list attachment metadata scoped to current runtime context."""
    tool = AttachmentTools()
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("hello", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_sample",
    )
    assert attachment is not None

    with tool_runtime_context(_tool_context(tmp_path, attachment_ids=(attachment.attachment_id,))):
        payload = json.loads(await tool.attachment("list"))

    assert payload["status"] == "ok"
    assert payload["tool"] == "attachments"
    assert payload["attachment_ids"] == ["att_sample"]
    assert payload["attachments"][0]["attachment_id"] == "att_sample"
    assert payload["attachments"][0]["available"] is True
    assert payload["attachments"][0]["local_path"] == str(attachment.local_path)


@pytest.mark.asyncio
async def test_attachments_tool_get_attachment_returns_local_path(tmp_path: Path) -> None:
    """Tool should resolve one context attachment by ID with local_path included."""
    tool = AttachmentTools()
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("hello", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_sample",
    )
    assert attachment is not None

    with tool_runtime_context(_tool_context(tmp_path, attachment_ids=(attachment.attachment_id,))):
        payload = json.loads(await tool.attachment("get", attachment_id="att_sample"))

    assert payload["status"] == "ok"
    assert payload["tool"] == "attachments"
    assert payload["attachment_id"] == "att_sample"
    assert payload["attachment"]["attachment_id"] == "att_sample"
    assert Path(payload["attachment"]["local_path"]).read_bytes() == attachment.local_path.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize("view", [False, True])
async def test_attachments_tool_get_attachment_rejects_out_of_context_ids(tmp_path: Path, view: bool) -> None:
    """Tool should reject attachment IDs not present in runtime context."""
    tool = AttachmentTools()
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("hello", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_sample",
    )
    assert attachment is not None

    with tool_runtime_context(_tool_context(tmp_path, attachment_ids=())):
        payload = json.loads(await tool.attachment("get", attachment_id="att_sample", view=view))

    assert payload["status"] == "error"
    assert payload["tool"] == "attachments"
    assert "not available in this context" in payload["message"]


@pytest.mark.asyncio
async def test_attachments_tool_get_attachment_reports_missing_metadata(tmp_path: Path) -> None:
    """A context attachment ID without a stored record is reported missing, not returned."""
    tool = AttachmentTools()

    with tool_runtime_context(_tool_context(tmp_path, attachment_ids=("att_gone",))):
        payload = json.loads(await tool.attachment("get", attachment_id="att_gone"))

    assert payload == {
        "attachment_id": "att_gone",
        "message": "Attachment metadata not found: att_gone",
        "status": "error",
        "tool": "attachments",
    }


@pytest.mark.asyncio
async def test_attachments_tool_rejects_blank_ids_and_paths(tmp_path: Path) -> None:
    """A blank attachment ID or file path names nothing, so it is refused before any lookup."""
    tool = AttachmentTools()

    with tool_runtime_context(_tool_context(tmp_path, attachment_ids=())):
        fetched = json.loads(await tool.attachment("get", attachment_id="  "))
        registered = json.loads(await tool.attachment("register", path="  "))

    assert (fetched["status"], fetched["message"]) == ("error", "attachment_id must be a non-empty string.")
    assert (registered["status"], registered["message"]) == ("error", "path must be a non-empty string.")


@pytest.mark.asyncio
async def test_get_attachment_view_returns_image_media(tmp_path: Path) -> None:
    """Registered images reach the model as media, not just a path in JSON."""
    image_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aX1cAAAAASUVORK5CYII=",
    )
    image_path = tmp_path / "plot.jpg"  # Byte detection must win over the extension.
    image_path.write_bytes(image_bytes)
    tool = AttachmentTools(tool_output_workspace_root=tmp_path)
    with tool_runtime_context(_tool_context(tmp_path)):
        registered = json.loads(await tool.attachment("register", path="plot.jpg"))
        attachment_id = registered["attachment_id"]
        metadata = await tool.attachment("get", attachment_id=attachment_id)
        result = await toolkit_offers(tool, "attachment").entrypoint(
            action="get",
            attachment_id=attachment_id,
            view=True,
        )

    assert isinstance(result, ToolValue)
    receipt = json.loads(result.content)
    assert receipt.items() >= json.loads(metadata).items()
    assert receipt["view_status"] == "ready"
    assert result.images
    assert len(result.images) == 1
    assert result.images[0].content == image_bytes
    assert result.images[0].mime_type == "image/png"
    assert result.images[0].id.startswith("mindroom_viewed_")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("room_id", "in_turn_ids", "parent_scopes", "viewable"),
    [
        ("!room:localhost", True, frozenset(), True),
        ("!other:localhost", True, frozenset({("!other:localhost", "$parent:localhost")}), True),
        ("!other:localhost", True, frozenset(), False),
        ("!other:localhost", True, frozenset({("!other:localhost", "$different_parent:localhost")}), False),
        ("!other:localhost", False, frozenset({("!other:localhost", "$parent:localhost")}), False),
    ],
    ids=[
        "same-room-fork",
        "cross-room-fork-in-parent-scopes",
        "other-room-listed-without-parent-scope",
        "other-room-listed-wrong-parent-thread",
        "other-room-runtime-id-only",
    ],
)
async def test_get_attachment_view_shows_an_image_the_turn_was_given_from_another_thread_of_its_room(
    tmp_path: Path,
    room_id: str,
    in_turn_ids: bool,
    parent_scopes: frozenset[tuple[str, str]],
    viewable: bool,
) -> None:
    """Vetted fork attachments (same- or cross-room) are viewable; arbitrary other-room IDs stay out."""
    image_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aX1cAAAAASUVORK5CYII=",
    )
    image_path = tmp_path / "parent.png"
    image_path.write_bytes(image_bytes)
    attachment = register_local_attachment(
        tmp_path,
        image_path,
        kind="image",
        attachment_id="att_parent",
        mime_type="image/png",
        room_id=room_id,
        thread_id="$parent:localhost",
    )
    assert attachment is not None
    context = _tool_context(
        tmp_path,
        attachment_ids=("att_parent",) if in_turn_ids else (),
        fork_parent_scopes=parent_scopes,
    )
    if not in_turn_ids:
        context.runtime_attachment_ids.append("att_parent")

    with tool_runtime_context(context):
        result = await toolkit_offers(AttachmentTools(), "attachment").entrypoint(
            action="get",
            attachment_id="att_parent",
            view=True,
        )

    if viewable:
        assert isinstance(result, ToolValue)
        assert result.images
    else:
        assert "outside the authorized conversation context" in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "payload_bytes", "media_field", "mime_type"),
    [
        ("recording.mp3", b"ID3 audio bytes", "audios", "audio/mpeg"),
        ("document.pdf", b"%PDF-1.4 document bytes", "files", "application/pdf"),
        ("notes.txt", b"Read these notes", "files", "text/plain"),
        ("archive.zip", b"PK archive bytes", "files", "application/zip"),
        ("email.eml", b"Subject: Notes\n\nRead these notes", "files", "message/rfc822"),
        ("clip.mp4", b"video bytes", "videos", "video/mp4"),
    ],
)
async def test_get_attachment_view_returns_other_media(
    tmp_path: Path,
    filename: str,
    payload_bytes: bytes,
    media_field: str,
    mime_type: str,
) -> None:
    """The model, offered ``view``, gets audio, documents, and video in their native model media fields."""
    (tmp_path / filename).write_bytes(payload_bytes)
    tool = AttachmentTools(tool_output_workspace_root=tmp_path)
    attachment_fn = toolkit_offers(tool, "attachment")
    assert "view" in attachment_fn.parameters["properties"]
    with tool_runtime_context(_tool_context(tmp_path)):
        registered = json.loads(await tool.attachment("register", path=filename))
        result = await attachment_fn.entrypoint(action="get", attachment_id=registered["attachment_id"], view=True)

    assert isinstance(result, ToolValue)
    media = {"audios": result.audios, "files": result.files, "videos": result.videos}[media_field]
    assert len(media) == 1
    assert media[0].content == payload_bytes
    assert media[0].mime_type == mime_type
    if result.audios:
        assert result.audios[0].format == "mp3"
    if result.files:
        assert result.files[0].filename == filename


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "container", "mime"),
    [("clip.MKV", "matroska", "video/x-matroska"), ("clip.m4v", "ipod", "video/x-m4v")],
)
async def test_view_and_register_video_without_host_mime_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    container: str,
    mime: str,
) -> None:
    """The original container works by path and attachment ID even on a host that knows neither suffix."""
    monkeypatch.setattr("mindroom.llm.media.mimetypes.guess_type", lambda _: (None, None))
    original = clip_bytes(container_format=container)
    (tmp_path / filename).write_bytes(original)
    assert named_mime_type(filename) == mime
    by_path = view_agent_media(filename, workspace=tmp_path, file_access="workspace")
    tool = AttachmentTools(tool_output_workspace_root=tmp_path)
    with tool_runtime_context(_tool_context(tmp_path)):
        registered = json.loads(await tool.attachment("register", path=filename))
        by_id = await toolkit_offers(tool, "attachment").entrypoint(
            action="get",
            attachment_id=registered["attachment_id"],
            view=True,
        )
    assert isinstance(by_id, ToolValue)
    for viewed in (by_path, by_id):
        [video] = viewed.videos
        assert (video.mime_type, video.content) == (mime, original)

    (tmp_path / filename).write_bytes(image_bytes())
    disguised = view_agent_media(filename, workspace=tmp_path, file_access="workspace")
    assert disguised.images
    assert not disguised.videos


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "data"),
    [("empty.pdf", b""), ("archive.tar", b"tar archive bytes"), ("rows.csv.gz", b"\x1f\x8b\x08\x00gzip")],
)
async def test_get_attachment_view_rejects_unusable_documents(tmp_path: Path, filename: str, data: bytes) -> None:
    """Empty and unsupported documents give a recoverable tool error, not an exception.

    A compressed name such as ``rows.csv.gz`` names no type: its bytes are not CSV.
    """
    (tmp_path / filename).write_bytes(data)
    tool = AttachmentTools(tool_output_workspace_root=tmp_path)
    with tool_runtime_context(_tool_context(tmp_path)):
        registered = json.loads(await tool.attachment("register", path=filename))
        result = await tool.attachment("get", attachment_id=registered["attachment_id"], view=True)

    assert isinstance(result, str)
    assert json.loads(result)["status"] == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "mime_type", "data"),
    [
        ("document.pdf", "application/pdf", b"%PDF-1.4 document bytes"),
        ("config.yaml", "application/x-yaml", b"replicas: 3\n"),
        ("rows.tsv", "text/tab-separated-values", b"a\tb\n"),
        ("server.log", "text/x-log", b"12:00 ERROR crashed\n"),
        ("feed.xml", "application/xml", b"<feed/>"),
    ],
)
async def test_get_attachment_view_reopens_a_document_under_its_source_name(
    tmp_path: Path,
    filename: str,
    mime_type: str,
    data: bytes,
) -> None:
    """An earlier message's PDF or text file of any text type reopens as a file the model reads.

    Registration keeps the source name because the retained copy has an opaque name.
    """
    local_path = tmp_path / filename
    local_path.write_bytes(data)
    attachment = register_local_attachment(tmp_path, local_path, kind="file", mime_type=mime_type)
    assert attachment is not None
    assert attachment.local_path.name != filename
    with tool_runtime_context(_tool_context(tmp_path, attachment_ids=(attachment.attachment_id,))):
        result = await AttachmentTools().attachment("get", attachment_id=attachment.attachment_id, view=True)

    assert isinstance(result, ToolValue)
    assert [(file.content, file.mime_type, file.filename) for file in result.files] == [(data, mime_type, filename)]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["non_image", "oversized", "missing", "missing_save", "save_and_view"])
async def test_get_attachment_view_rejects_unusable_images(tmp_path: Path, case: str) -> None:
    """Viewing or saving must fail explicitly rather than forward unusable media or silently save."""
    image_path = tmp_path / "plot.png"
    image_path.write_bytes(b"not an image")
    tool = AttachmentTools(tool_output_workspace_root=tmp_path)
    with tool_runtime_context(_tool_context(tmp_path)):
        registered = json.loads(await tool.attachment("register", path="plot.png"))
        retained_path = Path(registered["attachment"]["local_path"])
        if case == "oversized":
            os.truncate(retained_path, 20 * 1024 * 1024 + 1)
        elif case in {"missing", "missing_save"}:
            retained_path.unlink()
        result = await tool.attachment(
            "get",
            attachment_id=registered["attachment_id"],
            view=case != "missing_save",
            mindroom_output_path="copy.png" if case in {"missing_save", "save_and_view"} else None,
        )

    assert isinstance(result, str)
    payload = json.loads(result)
    assert payload["status"] == "error"
    expected = {
        "non_image": "PNG, JPEG, GIF or WebP",
        "oversized": "size limit",
        "missing": "missing on disk",
        "missing_save": "missing on disk",
        "save_and_view": "cannot be combined",
    }
    assert expected[case] in payload["message"]
    assert not (tmp_path / "copy.png").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "filename", "mime_type", "wire_mime"),
    [
        pytest.param("audio", "sound.mp3", None, "audio/mpeg", id="audio"),
        pytest.param("audio", "sound.m4a", "application/octet-stream", "audio/mp4", id="audio-generic"),
        pytest.param("video", "clip.mp4", None, "video/mp4", id="video"),
    ],
)
@pytest.mark.parametrize("rejected", [False, True])
async def test_native_attachment_has_same_id_and_bytes_after_model_delivery(
    tmp_path: Path,
    kind: Literal["audio", "video"],
    filename: str,
    mime_type: str | None,
    wire_mime: str,
    rejected: bool,
) -> None:
    """Native delivery and provider rejection both leave the original retained bytes accessible by ID."""
    sample = tmp_path / filename
    original = b"original media bytes"
    sample.write_bytes(original)
    record = register_local_attachment(tmp_path, sample, kind=kind, attachment_id="att_sample", mime_type=mime_type)
    assert record is not None
    assert record.mime_type == mime_type
    assert record.local_path.suffix == ".bin"
    audio, images, files, videos = attachment_records_to_media([record])
    message = Message(
        role="user",
        content=format_attachments_prompt([record]),
        audio=audio,
        images=images,
        files=files,
        videos=videos,
    )
    family = FAMILIES["openai_responses" if kind == "audio" else "openai_chat"]
    config = (
        {**family.config, "id": "gpt-6.3-astra", "extra_kwargs": {}}
        if kind == "audio"
        else {"provider": "llama_cpp", "id": "glimmer"}
    )
    error = httpx.Response(400, json={"error": {"message": f"Could not decode {kind} format"}})
    wire = Wire(*([error] if rejected else []), family.reply())
    await complete(
        pipeline_provider(openai_family_adapter(config, tmp_path, wire.respond)),
        ModelRequest(messages=[message]),
    )

    assert f"data:{wire_mime};base64,{base64.b64encode(original).decode()}" in json.dumps(wire.body(0))
    assert record.attachment_id in json.dumps(wire.body(0))
    assert len(wire.requests) == (2 if rejected else 1)
    if rejected:
        assert not sends(wire.body(), original)
        assert record.attachment_id in json.dumps(wire.body())

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tool = AttachmentTools(tool_output_workspace_root=workspace)
    with tool_runtime_context(
        _tool_context(
            tmp_path,
            attachment_ids=(record.attachment_id,),
            process_env={"MINDROOM_UNSAFE_ALLOW_LOCAL_EXECUTION_TOOLS": "true"},
        ),
    ):
        saved = json.loads(
            await tool.attachment(action="get", attachment_id=record.attachment_id, mindroom_output_path=sample.name),
        )
    assert saved["attachment_id"] == record.attachment_id
    assert (workspace / sample.name).read_bytes() == original


@pytest.mark.asyncio
async def test_attachments_tool_get_attachment_mindroom_output_path_writes_primary_workspace(
    tmp_path: Path,
) -> None:
    """Unsafe-local opt-in should write attachment bytes into the primary workspace."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tool = AttachmentTools(tool_output_workspace_root=workspace)
    sample_file = tmp_path / "sample.txt"
    sample_file.write_bytes(b"hello")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_sample",
    )
    assert attachment is not None

    with tool_runtime_context(
        _tool_context(
            tmp_path,
            attachment_ids=(attachment.attachment_id,),
            process_env={"MINDROOM_UNSAFE_ALLOW_LOCAL_EXECUTION_TOOLS": "true"},
        ),
    ):
        payload = json.loads(
            await tool.attachment("get", attachment_id="att_sample", mindroom_output_path="inputs/sample.txt"),
        )

    saved_path = workspace / "inputs" / "sample.txt"
    assert saved_path.read_bytes() == b"hello"
    assert stat.S_IMODE(saved_path.stat().st_mode) == 0o600
    assert payload["status"] == "ok"
    assert payload["attachment_id"] == "att_sample"
    assert payload["attachment"]["save_path"] == "inputs/sample.txt"
    assert payload["attachment"]["size_bytes"] == 5
    assert "sha256" in payload["attachment"]
    assert "local_path" not in payload["attachment"]
    assert payload["mindroom_tool_output"] == {
        "status": "saved_to_file",
        "path": "inputs/sample.txt",
        "bytes": 5,
        "format": "binary",
        "overwritten": False,
        "sha256": hashlib.sha256(b"hello").hexdigest(),
    }


def test_attachments_tool_get_attachment_schema_describes_output_path() -> None:
    """The bespoke attachment save arg should still carry the canonical output-path description."""
    tool = AttachmentTools()

    parameters = toolkit_offers(tool, "attachment").parameters
    schema = parameters["properties"]

    assert schema["action"]["enum"] == ["list", "get", "register", "inline_image"]
    assert parameters["required"] == ["action"]
    assert schema["attachment_id"]["type"] == "string"
    assert "anyOf" not in schema["attachment_id"]
    assert schema["view"]["type"] == "boolean"
    assert "view" not in parameters["required"]
    assert schema["mindroom_output_path"] == {
        "type": "string",
        "description": (
            "Optional workspace-relative path: save raw bytes (get) or JSON output to file and return a receipt."
        ),
    }
    assert "mindroom_output_path" not in parameters["required"]
    assert "save_to_disk" not in schema
    assert toolkit_offers(tool, "attachment").offer_background_after is True
    assert toolkit_offers(tool, "attachment").offer_output_path is True
    offered_view_file = toolkit_offers(tool, "view_file")
    assert (offered_view_file.offer_background_after, offered_view_file.offer_output_path) == (False, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("save_target", ["local", "worker", "no_workspace"])
@pytest.mark.parametrize("unsafe_path", ["", "  ", "..", "../escape.txt", "/abs/path", "foo\x00bar", "$HOME/x", "~/x"])
async def test_attachments_tool_get_attachment_mindroom_output_path_rejects_unsafe_paths(
    tmp_path: Path,
    unsafe_path: str,
    save_target: str,
) -> None:
    """Attachment save paths should be rejected by the output path policy before any attachment bytes are read."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    if save_target == "local":
        tool = AttachmentTools(tool_output_workspace_root=workspace)
    elif save_target == "worker":
        tool = _worker_attachment_tool(tmp_path, runtime_env=_WORKER_RUNTIME_ENV, workspace_in_worker=True)
    else:
        tool = AttachmentTools()
    sample_file = tmp_path / "sample.txt"
    sample_file.write_bytes(b"hello")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_sample",
    )
    assert attachment is not None

    with (
        tool_runtime_context(_tool_context(tmp_path, attachment_ids=(attachment.attachment_id,))),
        patch(
            "mindroom.custom_tools.attachments._read_attachment_bytes",
            side_effect=AssertionError("attachment bytes were read"),
        ),
        patch("mindroom.custom_tools.attachments.save_attachment_to_worker") as mocked_save,
    ):
        payload = json.loads(await tool.attachment("get", attachment_id="att_sample", mindroom_output_path=unsafe_path))

    assert payload["status"] == "error"
    assert "mindroom_output_path" in payload["message"]
    mocked_save.assert_not_called()
    assert not any(workspace.rglob("*"))


@pytest.mark.asyncio
async def test_attachments_tool_get_attachment_out_of_context_save_does_not_send_bytes(
    tmp_path: Path,
) -> None:
    """Out-of-context IDs should fail before reading or sending attachment bytes."""
    workspace = tmp_path / "workspace"
    tool = AttachmentTools(tool_output_workspace_root=workspace)
    sample_file = tmp_path / "sample.txt"
    sample_file.write_bytes(b"hello")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_sample",
    )
    assert attachment is not None

    with (
        tool_runtime_context(_tool_context(tmp_path, attachment_ids=())),
        patch("mindroom.custom_tools.attachments.save_attachment_to_worker") as mocked_save,
    ):
        payload = json.loads(
            await tool.attachment("get", attachment_id="att_sample", mindroom_output_path="sample.txt"),
        )

    assert payload["status"] == "error"
    assert "not available in this context" in payload["message"]
    mocked_save.assert_not_called()
    assert not workspace.exists()


@pytest.mark.asyncio
async def test_attachments_tool_get_attachment_execution_mode_off_saves_primary_workspace(
    tmp_path: Path,
) -> None:
    """A worker target should not redirect attachments when workspace tools are configured local."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    runtime_env = {
        "MINDROOM_SANDBOX_EXECUTION_MODE": "off",
        "MINDROOM_WORKER_BACKEND": "kubernetes",
        "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
    }
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env=runtime_env,
    )
    tool = AttachmentTools(
        runtime_paths=runtime_paths,
        worker_target=_shared_worker_target(),
        tool_output_workspace_root=workspace,
    )
    sample_file = tmp_path / "sample.txt"
    sample_file.write_bytes(b"hello")
    attachment = register_local_attachment(tmp_path, sample_file, kind="file", attachment_id="att_sample")
    assert attachment is not None

    with (
        tool_runtime_context(
            _tool_context(tmp_path, attachment_ids=(attachment.attachment_id,), process_env=runtime_env),
        ),
        patch("mindroom.custom_tools.attachments.save_attachment_to_worker") as mocked_save,
    ):
        payload = json.loads(
            await tool.attachment("get", attachment_id="att_sample", mindroom_output_path="inputs/sample.txt"),
        )

    assert payload["status"] == "ok"
    assert (workspace / "inputs" / "sample.txt").read_bytes() == b"hello"
    mocked_save.assert_not_called()


@pytest.mark.parametrize(
    ("proxy_tools", "uses_worker"),
    [pytest.param("shell", True, id="workspace-tool-routes"), pytest.param("calculator", False, id="none-routes")],
)
def test_attachments_a_tool_builds_save_where_the_sandbox_settings_route_workspace_tools(
    tmp_path: Path,
    proxy_tools: str,
    uses_worker: bool,
) -> None:
    """Attachments a plugin builds without the agent's placement save where the sandbox routes workspace tools."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MINDROOM_SANDBOX_EXECUTION_MODE": "selective",
            "MINDROOM_SANDBOX_PROXY_TOOLS": proxy_tools,
            "MINDROOM_SANDBOX_PROXY_URL": "http://sandbox.invalid",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
        },
    )

    attachments = get_tool_by_name(
        "attachments",
        runtime_paths,
        worker_target=_shared_worker_target(),
        tools=builtin_tool_registry(),
    )

    assert attachments._workspace_in_worker is uses_worker


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_tools",
    [
        ["coding"],
        ["filesystem"],
        ["shell", "coding"],
    ],
)
async def test_attachments_tool_get_attachment_selective_proxy_uses_worker_for_workspace_consumers(
    tmp_path: Path,
    worker_tools: list[str],
) -> None:
    """Attachment saves should land on the worker when the agent's workspace tools run there."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    runtime_env = {
        "MINDROOM_SANDBOX_EXECUTION_MODE": "selective",
        "MINDROOM_SANDBOX_PROXY_TOOLS": ",".join(worker_tools),
        "MINDROOM_WORKER_BACKEND": "kubernetes",
        "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
    }
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env=runtime_env,
    )
    placement = tool_placement(runtime_paths, builtin_tool_registry())
    config = Config(
        agents={"openclaw": AgentConfig(display_name="OpenClaw", tools=worker_tools, worker_tools=worker_tools)},
    )
    agent_tools = resolve_agent_tools(config, "openclaw", builtin_tool_registry())
    workspace_in_worker = agent_tools.workspace_in_worker(agent_tools.tool_names, placement)
    assert workspace_in_worker is True
    tool = AttachmentTools(
        runtime_paths=runtime_paths,
        worker_target=_shared_worker_target(),
        workspace_in_worker=workspace_in_worker,
        tool_output_workspace_root=workspace,
    )
    sample_file = tmp_path / "sample.txt"
    sample_file.write_bytes(b"hello")
    attachment = register_local_attachment(tmp_path, sample_file, kind="file", attachment_id="att_sample")
    assert attachment is not None

    with (
        tool_runtime_context(
            _tool_context(tmp_path, attachment_ids=(attachment.attachment_id,), process_env=runtime_env),
        ),
        patch(
            "mindroom.custom_tools.attachments.save_attachment_to_worker",
            return_value=SimpleNamespace(
                worker_path="inputs/sample.txt",
                size_bytes=5,
                sha256="sha256",
            ),
        ) as mocked_save,
    ):
        payload = json.loads(
            await tool.attachment("get", attachment_id="att_sample", mindroom_output_path="inputs/sample.txt"),
        )

    assert payload["status"] == "ok"
    assert payload["attachment"]["save_path"] == "inputs/sample.txt"
    assert payload["mindroom_tool_output"] == {
        "status": "saved_to_file",
        "path": "inputs/sample.txt",
        "bytes": 5,
        "format": "binary",
        "sha256": "sha256",
    }
    assert not any(workspace.rglob("*"))
    mocked_save.assert_called_once()


_WORKER_RUNTIME_ENV = {
    "MINDROOM_SANDBOX_EXECUTION_MODE": "selective",
    "MINDROOM_SANDBOX_PROXY_TOOLS": "file",
    "MINDROOM_WORKER_BACKEND": "kubernetes",
    "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
}


def _worker_attachment_tool(
    tmp_path: Path,
    *,
    runtime_env: dict[str, str],
    workspace_in_worker: bool,
) -> AttachmentTools:
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env=runtime_env,
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    return AttachmentTools(
        runtime_paths=runtime_paths,
        worker_target=_shared_worker_target(),
        workspace_in_worker=workspace_in_worker,
        tool_output_workspace_root=workspace,
    )


@pytest.mark.asyncio
async def test_attachments_tool_get_attachment_worker_save_ignores_primary_workspace_conflicts(
    tmp_path: Path,
) -> None:
    """Worker saves should not validate against local-only filesystem state."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "inputs").write_text("local conflict", encoding="utf-8")
    tool = _worker_attachment_tool(tmp_path, runtime_env=_WORKER_RUNTIME_ENV, workspace_in_worker=True)
    sample_file = tmp_path / "sample.txt"
    sample_file.write_bytes(b"hello")
    attachment = register_local_attachment(tmp_path, sample_file, kind="file", attachment_id="att_sample")
    assert attachment is not None

    with (
        tool_runtime_context(
            _tool_context(tmp_path, attachment_ids=(attachment.attachment_id,), process_env=_WORKER_RUNTIME_ENV),
        ),
        patch(
            "mindroom.custom_tools.attachments.save_attachment_to_worker",
            return_value=SimpleNamespace(
                worker_path="inputs/sample.txt",
                size_bytes=5,
                sha256="sha256",
            ),
        ) as mocked_save,
    ):
        payload = json.loads(
            await tool.attachment("get", attachment_id="att_sample", mindroom_output_path="inputs/sample.txt"),
        )

    assert payload["status"] == "ok"
    assert payload["attachment"]["save_path"] == "inputs/sample.txt"
    mocked_save.assert_called_once()


@pytest.mark.asyncio
async def test_attachments_tool_get_attachment_worker_save_does_not_block_event_loop(
    tmp_path: Path,
) -> None:
    """The async attachment tool should not run the blocking worker upload on the event loop."""
    tool = _worker_attachment_tool(tmp_path, runtime_env=_WORKER_RUNTIME_ENV, workspace_in_worker=True)
    sample_file = tmp_path / "sample.txt"
    sample_file.write_bytes(b"hello")
    attachment = register_local_attachment(tmp_path, sample_file, kind="file", attachment_id="att_sample")
    assert attachment is not None
    save_finished = False
    marker_observed_save_finished: bool | None = None

    def blocking_save(**_kwargs: object) -> SimpleNamespace:
        nonlocal save_finished
        time.sleep(0.05)
        save_finished = True
        return SimpleNamespace(
            worker_path="inputs/sample.txt",
            size_bytes=5,
            sha256="sha256",
        )

    async def marker() -> None:
        nonlocal marker_observed_save_finished
        await asyncio.sleep(0.01)
        marker_observed_save_finished = save_finished

    with (
        tool_runtime_context(
            _tool_context(tmp_path, attachment_ids=(attachment.attachment_id,), process_env=_WORKER_RUNTIME_ENV),
        ),
        patch("mindroom.custom_tools.attachments.save_attachment_to_worker", side_effect=blocking_save),
    ):
        payload_task = asyncio.create_task(
            tool.attachment("get", attachment_id="att_sample", mindroom_output_path="inputs/sample.txt"),
        )
        marker_task = asyncio.create_task(marker())
        payload = json.loads(await payload_task)
        await marker_task

    assert payload["status"] == "ok"
    assert marker_observed_save_finished is False


@pytest.mark.asyncio
async def test_attachments_tool_get_attachment_worker_save_protocol_error_returns_payload(
    tmp_path: Path,
) -> None:
    """Worker-save transport/protocol exceptions should be normal attachment tool errors."""
    tool = _worker_attachment_tool(tmp_path, runtime_env=_WORKER_RUNTIME_ENV, workspace_in_worker=True)
    sample_file = tmp_path / "sample.txt"
    sample_file.write_bytes(b"hello")
    attachment = register_local_attachment(tmp_path, sample_file, kind="file", attachment_id="att_sample")
    assert attachment is not None

    with (
        tool_runtime_context(
            _tool_context(tmp_path, attachment_ids=(attachment.attachment_id,), process_env=_WORKER_RUNTIME_ENV),
        ),
        patch("mindroom.custom_tools.attachments.save_attachment_to_worker", side_effect=TypeError("bad receipt")),
    ):
        payload = json.loads(
            await tool.attachment("get", attachment_id="att_sample", mindroom_output_path="inputs/sample.txt"),
        )

    assert payload["status"] == "error"
    assert payload["tool"] == "attachments"
    assert "bad receipt" in payload["message"]
    assert not any((tmp_path / "workspace").rglob("*"))


def test_view_file_finds_only_files_it_may_read(tmp_path: Path) -> None:
    """A path view_file finds lies inside the workspace under workspace access, a worker's included."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "plot.png").write_bytes(b"png")
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"png")
    tool = AttachmentTools(tool_output_workspace_root=workspace)

    assert tool.views("plot.png")
    assert tool.views(str(workspace / "plot.png"))
    assert not tool.views(str(outside))
    assert not tool.views("missing.png")
    in_worker = AttachmentTools(tool_output_workspace_root=workspace, workspace_in_worker=True)
    assert in_worker.views("only-in-the-worker.png")
    assert in_worker.views(str(workspace / "plot.png"))
    assert not in_worker.views(str(outside))
    unrestricted = AttachmentTools(
        tool_output_workspace_root=workspace,
        workspace_in_worker=True,
        file_access="unrestricted",
    )
    assert unrestricted.views(str(outside))


@pytest.mark.asyncio
async def test_view_file_in_a_worker_needs_no_tool_runtime_context(tmp_path: Path) -> None:
    """A turn without a room sets no tool runtime context; the worker view sends the config the toolkit was built with."""
    config = Config(agents={"openclaw": AgentConfig(display_name="OpenClaw")})
    tool = get_tool_by_name(
        "attachments",
        resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path),
        runtime_config=config,
        worker_target=_shared_worker_target(),
        workspace_in_worker=True,
        tool_output_workspace_root=tmp_path / "workspace",
        tools=builtin_tool_registry(),
    )
    assert isinstance(tool, AttachmentTools)
    viewed = ToolValue(content=json.dumps({"path": "plot.png", "view_status": "ready"}))

    with patch("mindroom.custom_tools.attachments.view_file_from_worker", return_value=viewed) as view:
        result = await tool.view_file("plot.png")

    assert result == viewed
    assert view.call_args.kwargs["runtime_config"] is config


@pytest.mark.asyncio
async def test_worker_video_view_charges_the_snapshot_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Worker transfer keeps its own limit but admitted bytes still count toward ordinary run retention."""
    monkeypatch.setattr(video_snapshots, "_MAX_VIDEO_SNAPSHOT_BYTES", 4)
    tool = AttachmentTools(
        runtime_paths=resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path),
        workspace_in_worker=True,
    )
    viewed = ToolValue(content="", videos=(Video(content=b"clip"),))
    with (
        patch("mindroom.custom_tools.attachments.view_file_from_worker", return_value=viewed),
        video_snapshots.VideoSnapshotBudget([]).bind(),
    ):
        first = await tool.view_file("clip.mp4")
        second = await tool.view_file("clip.mp4")

    assert [video.content for video in first.videos] == [b"clip"]
    assert not second.videos
    assert "video snapshot limit" in json.loads(second.content)["message"]


@pytest.mark.asyncio
async def test_view_file_worker_failure_returns_view_error(tmp_path: Path) -> None:
    """A worker view that fails reports the failure in the view receipt instead of raising."""
    tool = _worker_attachment_tool(tmp_path, runtime_env=_WORKER_RUNTIME_ENV, workspace_in_worker=True)

    with patch("mindroom.custom_tools.attachments.view_file_from_worker", side_effect=RuntimeError("worker down")):
        result = await tool.view_file("plot.png")

    assert json.loads(result.content) == {
        "message": "worker down",
        "path": "plot.png",
        "tool": "view_file",
        "view_status": "error",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("inline_limit_env", "expected_error"),
    [
        ({}, None),
        (
            {"MINDROOM_ATTACHMENT_INLINE_SAVE_MAX_BYTES": str(16 * 1024 * 1024)},
            "Attachment att_archive exceeds inline worker-transfer size limit (16777217 bytes > 16777216 bytes).",
        ),
    ],
)
async def test_get_attachment_worker_save_accepts_attachments_over_16_mib_unless_lowered(
    tmp_path: Path,
    inline_limit_env: dict[str, str],
    expected_error: str | None,
) -> None:
    """A received file above 16 MiB reaches the worker unless an operator lowers the inline cap."""
    runtime_env = {**_WORKER_RUNTIME_ENV, **inline_limit_env}
    tool = _worker_attachment_tool(tmp_path, runtime_env=runtime_env, workspace_in_worker=True)
    size_bytes = 16 * 1024 * 1024 + 1
    sample_file = tmp_path / "archive.zip"
    sample_file.write_bytes(b"PK")
    attachment = register_local_attachment(tmp_path, sample_file, kind="file", attachment_id="att_archive")
    assert attachment is not None
    os.truncate(attachment.local_path, size_bytes)

    with (
        tool_runtime_context(
            _tool_context(tmp_path, attachment_ids=(attachment.attachment_id,), process_env=runtime_env),
        ),
        patch(
            "mindroom.custom_tools.attachments.save_attachment_to_worker",
            return_value=SimpleNamespace(worker_path="scratch/archive.zip", size_bytes=size_bytes, sha256="sha256"),
        ) as mocked_save,
    ):
        payload = json.loads(
            await tool.attachment("get", attachment_id="att_archive", mindroom_output_path="scratch/archive.zip"),
        )

    if expected_error is None:
        assert payload["status"] == "ok"
        assert payload["mindroom_tool_output"]["bytes"] == size_bytes
        assert len(mocked_save.call_args.kwargs["payload_bytes"]) == size_bytes
    else:
        assert payload["status"] == "error"
        assert payload["message"] == expected_error
        mocked_save.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("uses_worker", [True, False])
async def test_attachment_metadata_shows_local_path_only_where_agent_tools_can_open_it(
    tmp_path: Path,
    uses_worker: bool,
) -> None:
    """Worker-routed agents are told to copy the file instead of getting a runtime path their tools cannot open."""
    tool = _worker_attachment_tool(
        tmp_path,
        runtime_env=_WORKER_RUNTIME_ENV,
        workspace_in_worker=uses_worker,
    )
    (tmp_path / "workspace" / "notes.txt").write_text("notes", encoding="utf-8")
    sample_file = tmp_path / "archive.zip"
    sample_file.write_bytes(b"PK")
    attachment = register_local_attachment(tmp_path, sample_file, kind="file", attachment_id="att_archive")
    assert attachment is not None

    with tool_runtime_context(
        _tool_context(tmp_path, attachment_ids=(attachment.attachment_id,), process_env=_WORKER_RUNTIME_ENV),
    ):
        metadata = json.loads(await tool.attachment("get", attachment_id="att_archive"))
        listing = json.loads(await tool.attachment("list"))
        registered = json.loads(await tool.attachment("register", path="notes.txt"))

    assert metadata["status"] == listing["status"] == registered["status"] == "ok"
    for payload in (metadata["attachment"], listing["attachments"][0], registered["attachment"]):
        assert payload["available"] is True
        if uses_worker:
            assert "local_path" not in payload
            assert "mindroom_output_path" in payload["usage"]
        else:
            assert Path(payload["local_path"]).is_file()
            assert "usage" not in payload


@pytest.mark.asyncio
async def test_matrix_message_attachments_sends_attachment_ids(tmp_path: Path) -> None:
    """Helper should resolve attachment IDs and upload them to Matrix."""
    sample_file = tmp_path / "upload.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_upload",
    )
    assert attachment is not None

    context = _tool_context(tmp_path, attachment_ids=("att_upload",))
    with (
        patch_send_file_outcome() as mocked,
        tool_runtime_context(context),
    ):
        result = json.loads(await MatrixMessageTools().matrix_message(action="send", attachments=["att_upload"]))

    assert result["status"] == "ok"
    assert result["attachment_event_ids"] == ["$file_evt"]
    assert result["resolved_attachment_ids"] == ["att_upload"]
    mocked.assert_awaited_once()


@pytest.mark.asyncio
async def test_matrix_message_attachments_tell_receivers_to_ignore_mentions_in_file_names(tmp_path: Path) -> None:
    """A file named after an agent must not wake that agent as the sending agent, whoever supplied the name."""
    sample_file = tmp_path / "@general.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(tmp_path, sample_file, kind="file", attachment_id="att_named")
    assert attachment is not None
    context = _tool_context(tmp_path, attachment_ids=("att_named",))
    context.client.rooms["!room:localhost"].encrypted = False
    media = RuntimeEncryptedMediaAttachment(
        attachment_id="att_media",
        filename="@general.png",
        url="mxc://localhost/media",
        key="key",
        iv="iv",
        sha256="hash",
        mime_type="image/png",
        size=1,
    )
    register_tool_runtime_media_attachment(context, media)
    sent_contents: list[dict[str, object]] = []

    async def capture_send(*, room_id: str, content: dict[str, object], **_kwargs: object) -> nio.RoomSendResponse:
        sent_contents.append(content)
        return nio.RoomSendResponse(f"$sent{len(sent_contents)}", room_id)

    context.client.room_send = AsyncMock(side_effect=capture_send)
    with (
        patch(
            "mindroom.matrix.client_delivery._upload_file_as_mxc_outcome",
            new=AsyncMock(return_value=("mxc://localhost/file", {"info": {"size": 7, "mimetype": "text/plain"}})),
        ),
        tool_runtime_context(context),
    ):
        result = json.loads(
            await MatrixMessageTools().matrix_message(action="send", attachments=["att_named", "att_media"]),
        )

    assert result["status"] == "ok"
    assert [content["body"] for content in sent_contents] == ["@general.txt", "@general.png"]
    assert all(content[SKIP_MENTIONS_KEY] is True for content in sent_contents)


@pytest.mark.asyncio
async def test_matrix_message_attachments_reuses_ephemeral_encrypted_media(tmp_path: Path) -> None:
    """Turn-scoped media sends reuse MXC ciphertext and never create a local attachment file."""
    context = _tool_context(tmp_path)
    attachment = RuntimeEncryptedMediaAttachment(
        attachment_id="att_screenshot",
        filename="desktop-screenshot.png",
        url="mxc://example.org/screenshot",
        key="key",
        iv="iv",
        sha256="hash",
        mime_type="image/png",
        size=123,
    )
    register_tool_runtime_media_attachment(context, attachment)

    with (
        patch(
            "mindroom.custom_tools.attachments.send_runtime_encrypted_media_message",
            new=AsyncMock(return_value="$image_evt"),
        ) as send_runtime_media,
        patch("mindroom.custom_tools.attachments.send_file_message_outcome", new=AsyncMock()) as send_file,
        tool_runtime_context(context),
    ):
        result = json.loads(
            await MatrixMessageTools().matrix_message(action="send", attachments=[attachment.attachment_id]),
        )

    assert result["status"] == "ok"
    assert result["attachment_event_ids"] == ["$image_evt"]
    assert result["resolved_attachment_ids"] == [attachment.attachment_id]
    send_runtime_media.assert_awaited_once_with(
        context.client,
        context.room_id,
        attachment,
        provenance=TurnOutput(context.turn_restrictions),
        thread_id=context.resolved_thread_id,
        latest_thread_event_id=context.resolved_thread_id,
        extra_content={SKIP_MENTIONS_KEY: True},
    )
    send_file.assert_not_awaited()
    assert not (tmp_path / "attachments").exists()
    assert not (tmp_path / "incoming_media").exists()

    with tool_runtime_context(context):
        payload = json.loads(await AttachmentTools().attachment("list", attachment_id=attachment.attachment_id))
    assert payload["attachments"] == [attachment.tool_payload()]
    assert payload["missing_attachment_ids"] == []


@pytest.mark.parametrize("existing_registry", ["attachment_ids", "runtime_attachment_ids"])
def test_runtime_media_registration_rejects_attachment_id_namespace_collisions(
    tmp_path: Path,
    existing_registry: str,
) -> None:
    """Runtime media must not shadow another attachment registry entry."""
    attachment = RuntimeEncryptedMediaAttachment(
        attachment_id="att_collision",
        filename="desktop-screenshot.png",
        url="mxc://example.org/screenshot",
        key="key",
        iv="iv",
        sha256="hash",
        mime_type="image/png",
        size=123,
    )
    context = _tool_context(
        tmp_path,
        attachment_ids=(attachment.attachment_id,) if existing_registry == "attachment_ids" else (),
    )
    if existing_registry == "runtime_attachment_ids":
        context.runtime_attachment_ids.append(attachment.attachment_id)

    with pytest.raises(ValueError, match="Runtime attachment ID collision"):
        register_tool_runtime_media_attachment(context, attachment)

    assert context.runtime_media_attachments == {}


def test_runtime_media_registration_is_idempotent(tmp_path: Path) -> None:
    """The same runtime media handle may be registered repeatedly without duplication."""
    context = _tool_context(tmp_path)
    attachment = RuntimeEncryptedMediaAttachment(
        attachment_id="att_screenshot",
        filename="desktop-screenshot.png",
        url="mxc://example.org/screenshot",
        key="key",
        iv="iv",
        sha256="hash",
        mime_type="image/png",
        size=123,
    )

    register_tool_runtime_media_attachment(context, attachment)
    register_tool_runtime_media_attachment(context, attachment)

    assert context.runtime_media_attachments == {attachment.attachment_id: attachment}
    assert context.runtime_attachment_ids == [attachment.attachment_id]


@pytest.mark.asyncio
async def test_matrix_message_attachments_reuses_latest_thread_event_id_for_multiple_files(tmp_path: Path) -> None:
    """Threaded attachment batches should resolve the latest event once and advance it locally."""
    first_file = tmp_path / "one.txt"
    second_file = tmp_path / "two.txt"
    first_file.write_text("one", encoding="utf-8")
    second_file.write_text("two", encoding="utf-8")
    first_attachment = register_local_attachment(
        tmp_path,
        first_file,
        kind="file",
        attachment_id="att_one",
    )
    second_attachment = register_local_attachment(
        tmp_path,
        second_file,
        kind="file",
        attachment_id="att_two",
    )
    assert first_attachment is not None
    assert second_attachment is not None

    context = _tool_context(tmp_path, attachment_ids=("att_one", "att_two"))
    context.conversation_reader.latest_thread_event_id = AsyncMock(return_value="$latest:localhost")

    with (
        patch(
            "mindroom.custom_tools.attachments.send_file_message_outcome",
            new=AsyncMock(
                side_effect=[delivered_matrix_event("$file_evt_1"), delivered_matrix_event("$file_evt_2")],
            ),
        ) as mock_send,
        tool_runtime_context(context),
    ):
        result = json.loads(
            await MatrixMessageTools().matrix_message(action="send", attachments=["att_one", "att_two"]),
        )

    assert result["status"] == "ok"
    assert result["attachment_event_ids"] == ["$file_evt_1", "$file_evt_2"]
    context.conversation_reader.latest_thread_event_id.assert_awaited_once_with(
        room_id=context.room_id,
        thread_id=context.thread_id,
        known_latest_thread_event_id=None,
    )
    first_call = mock_send.await_args_list[0]
    second_call = mock_send.await_args_list[1]
    assert first_call.kwargs["latest_thread_event_id"] == "$latest:localhost"
    assert second_call.kwargs["latest_thread_event_id"] == "$file_evt_1"


@pytest.mark.asyncio
async def test_attachments_tool_requires_context() -> None:
    """Tool should return an explicit error when runtime context is unavailable."""
    tool = AttachmentTools()
    with tool_runtime_context(None):
        payload = json.loads(await tool.attachment("list"))

    assert payload["status"] == "error"
    assert payload["tool"] == "attachments"
    assert "context" in payload["message"]


@pytest.mark.asyncio
async def test_matrix_message_attachments_cross_room_send_does_not_inherit_source_thread(tmp_path: Path) -> None:
    """Cross-room sends without explicit thread_id should not inherit source thread."""
    sample_file = tmp_path / "upload.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_cross",
    )
    assert attachment is not None

    ctx = _tool_context(tmp_path, attachment_ids=("att_cross",))
    assert ctx.thread_id is not None  # context has a thread
    # Add the target room so the join check passes
    ctx.client.rooms["!other:localhost"] = MagicMock()

    with (
        patch_send_file_outcome() as mocked,
        tool_runtime_context(ctx),
    ):
        result = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                attachments=["att_cross"],
                room_id="!other:localhost",
            ),
        )

    assert result["status"] == "ok"
    mocked.assert_awaited_once()
    call_kwargs = mocked.await_args.kwargs
    assert call_kwargs["thread_id"] is None  # must NOT inherit source thread


@pytest.mark.asyncio
async def test_attachments_tool_register_attachment_uses_resolved_thread_scope(tmp_path: Path) -> None:
    """Registering from a thread-start context should persist the resolved thread root."""
    tool = AttachmentTools(tool_output_workspace_root=tmp_path)
    generated_file = tmp_path / "generated.txt"
    generated_file.write_text("artifact", encoding="utf-8")
    ctx = _tool_context_with_thread_scope(
        tmp_path,
        thread_id=None,
        resolved_thread_id="$thread-root:localhost",
    )

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.attachment("register", path=str(generated_file)))

    assert payload["status"] == "ok"
    attachment = load_attachment(tmp_path, payload["attachment_id"])
    assert attachment is not None
    assert attachment.thread_id == "$thread-root:localhost"


@pytest.mark.asyncio
async def test_attachments_tool_register_attachment_resolves_relative_paths_from_workspace(tmp_path: Path) -> None:
    """Registering a relative file path should use the agent workspace root."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    generated_file = workspace / "scratch" / "generated.txt"
    generated_file.parent.mkdir()
    generated_file.write_text("artifact", encoding="utf-8")
    tool = AttachmentTools(tool_output_workspace_root=workspace)
    ctx = _tool_context(tmp_path)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.attachment("register", path="scratch/generated.txt"))

    assert payload["status"] == "ok"
    attachment = load_attachment(tmp_path, payload["attachment_id"])
    assert attachment is not None
    assert Path(payload["attachment"]["local_path"]).read_bytes() == attachment.local_path.read_bytes()
    assert attachment.local_path.parent == (tmp_path / "incoming_media").resolve()
    assert attachment.local_path.read_text(encoding="utf-8") == "artifact"
    assert attachment.filename == "generated.txt"


@pytest.mark.asyncio
async def test_attachments_tool_register_attachment_accepts_workspace_below_linked_ancestor(tmp_path: Path) -> None:
    """A configured workspace reached through a linked ancestor directory still registers relative files."""
    real_storage = tmp_path / "real"
    (real_storage / "workspace" / "scratch").mkdir(parents=True)
    (real_storage / "workspace" / "scratch" / "generated.txt").write_text("artifact", encoding="utf-8")
    (tmp_path / "linked").symlink_to(real_storage)
    tool = AttachmentTools(tool_output_workspace_root=tmp_path / "linked" / "workspace")

    with tool_runtime_context(_tool_context(tmp_path)):
        payload = json.loads(await tool.attachment("register", path="scratch/../scratch/generated.txt"))

    assert payload["status"] == "ok"
    assert Path(payload["attachment"]["local_path"]).read_text(encoding="utf-8") == "artifact"


@pytest.mark.asyncio
async def test_register_attachment_rejects_workspace_root_replaced_by_link(tmp_path: Path) -> None:
    """A workspace root swapped for a link to primary storage must not be opened through the link."""
    agent_root = tmp_path / "agent"
    agent_root.mkdir()
    credentials = tmp_path / "credentials"
    credentials.mkdir()
    (credentials / "gmail_credentials.json").write_text("SECRET_TOKEN", encoding="utf-8")
    (agent_root / "workspace").symlink_to(credentials)
    tool = AttachmentTools(tool_output_workspace_root=agent_root / "workspace")

    with tool_runtime_context(_tool_context(tmp_path)):
        payload = json.loads(await tool.attachment("register", path="gmail_credentials.json"))

    assert payload["status"] == "error"
    assert not (tmp_path / "attachments").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("use", ["view", "save", "send"])
async def test_registered_workspace_file_swapped_for_link_never_reads_link_target(
    tmp_path: Path,
    use: str,
) -> None:
    """Sandboxed code replacing a registered workspace file must not redirect later primary reads or sends."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    secret = tmp_path / "config.yaml"
    secret.write_text("SECRET_API_KEY", encoding="utf-8")
    notes = workspace / "notes.txt"
    notes.write_text("public notes", encoding="utf-8")
    tool = AttachmentTools(tool_output_workspace_root=workspace)
    ctx = _tool_context(tmp_path, process_env={"MINDROOM_UNSAFE_ALLOW_LOCAL_EXECUTION_TOOLS": "true"})

    with (
        tool_runtime_context(ctx),
        patch_send_file_outcome("$file") as send_file,
    ):
        attachment_id = json.loads(await tool.attachment("register", path="notes.txt"))["attachment_id"]
        notes.unlink()
        notes.symlink_to(secret)
        if use == "view":
            result = await tool.attachment("get", attachment_id=attachment_id, view=True)
            assert isinstance(result, ToolValue)
            assert result.files
            assert result.files[0].content == b"public notes"
        elif use == "save":
            payload = json.loads(
                await tool.attachment("get", attachment_id=attachment_id, mindroom_output_path="copy.txt"),
            )
            assert payload["status"] == "ok"
            assert (workspace / "copy.txt").read_text(encoding="utf-8") == "public notes"
        else:
            payload = json.loads(await MatrixMessageTools().matrix_message(action="send", attachments=[attachment_id]))
            assert payload["status"] == "ok"
            uploaded = send_file.await_args.args[2]
            assert not uploaded.is_relative_to(workspace)
            assert uploaded.read_text(encoding="utf-8") == "public notes"
            assert send_file.await_args.kwargs["filename"] == "notes.txt"
            assert send_file.await_args.kwargs["mimetype"] == "text/plain"


@pytest.mark.asyncio
async def test_get_attachment_view_rejects_linked_retained_media(tmp_path: Path) -> None:
    """Reads of retained media must not follow a link even inside primary-owned storage."""
    secret = tmp_path / "config.yaml"
    secret.write_text("SECRET_API_KEY", encoding="utf-8")
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("hello", encoding="utf-8")
    attachment = register_local_attachment(tmp_path, sample_file, kind="file", mime_type="text/plain")
    assert attachment is not None
    attachment.local_path.unlink()
    attachment.local_path.symlink_to(secret)

    with tool_runtime_context(_tool_context(tmp_path, attachment_ids=(attachment.attachment_id,))):
        result = await AttachmentTools().attachment("get", attachment_id=attachment.attachment_id, view=True)

    assert isinstance(result, str)
    payload = json.loads(result)
    assert payload["status"] == "error"
    assert "missing on disk" in payload["message"]


@pytest.mark.asyncio
async def test_attachments_tool_register_attachment_accepts_absolute_workspace_paths(tmp_path: Path) -> None:
    """An absolute path inside the workspace should still register."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    generated_file = workspace / "generated.txt"
    generated_file.write_text("artifact", encoding="utf-8")
    tool = AttachmentTools(tool_output_workspace_root=workspace)
    ctx = _tool_context(tmp_path)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.attachment("register", path=str(generated_file)))

    assert payload["status"] == "ok"
    assert Path(payload["attachment"]["local_path"]).read_bytes() == generated_file.read_bytes()


def _outside_workspace_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a workspace beside readable secrets reachable by path, link, and ``~``."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "secret.txt").write_text("secret", encoding="utf-8")
    (outside_dir / ".env").write_text("MINDROOM_API_KEY=secret", encoding="utf-8")
    (workspace / "workspace_link").symlink_to(outside_dir)
    monkeypatch.setenv("HOME", str(outside_dir))
    return workspace


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_path",
    ["/etc/passwd", "~/.env", "workspace_link/secret.txt", "../outside/secret.txt"],
)
async def test_attachments_tool_register_attachment_rejects_paths_outside_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested_path: str,
) -> None:
    """Absolute, home-relative, symlinked, and traversal paths must not escape the workspace."""
    workspace = _outside_workspace_secrets(tmp_path, monkeypatch)
    tool = AttachmentTools(tool_output_workspace_root=workspace)
    ctx = _tool_context(tmp_path)

    with (
        tool_runtime_context(ctx),
        patch("mindroom.custom_tools.attachments.register_local_attachment") as mocked_register,
    ):
        payload = json.loads(await tool.attachment("register", path=requested_path))

    assert payload["status"] == "error"
    assert "inside the agent workspace" in payload["message"]
    mocked_register.assert_not_called()


@pytest.mark.asyncio
async def test_attachments_tool_register_attachment_reports_os_errors(tmp_path: Path) -> None:
    """An OS-level path error must become an error payload, not an exception."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tool = AttachmentTools(tool_output_workspace_root=workspace)
    ctx = _tool_context(tmp_path)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.attachment("register", path="a" * 300))

    assert payload["status"] == "error"


@pytest.mark.asyncio
async def test_attachments_tool_register_attachment_requires_a_workspace(tmp_path: Path) -> None:
    """Without a workspace root, path registration must fail closed and read no file."""
    generated_file = tmp_path / "generated.txt"
    generated_file.write_text("artifact", encoding="utf-8")
    tool = AttachmentTools()
    ctx = _tool_context(tmp_path)

    with (
        tool_runtime_context(ctx),
        patch("mindroom.custom_tools.attachments.register_local_attachment") as mocked_register,
    ):
        payload = json.loads(await tool.attachment("register", path=str(generated_file)))

    assert payload["status"] == "error"
    assert "requires an agent workspace" in payload["message"]
    mocked_register.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("file_access", ["workspace", "unrestricted"])
@pytest.mark.parametrize(
    ("requested_path", "expected_name"),
    [
        ("{outside}/secret.txt", "secret.txt"),
        ("~/.env", ".env"),
        ("workspace_link/secret.txt", "secret.txt"),
        ("../outside/secret.txt", "secret.txt"),
    ],
)
async def test_attachments_tool_register_attachment_outside_workspace_follows_file_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_access: FileAccess,
    requested_path: str,
    expected_name: str,
) -> None:
    """Unrestricted agents register any readable file; workspace agents keep the rejection."""
    workspace = _outside_workspace_secrets(tmp_path, monkeypatch)
    tool = AttachmentTools(tool_output_workspace_root=workspace, file_access=file_access)

    with tool_runtime_context(_tool_context(tmp_path)):
        payload = json.loads(
            await tool.attachment("register", path=requested_path.format(outside=tmp_path / "outside")),
        )

    if file_access == "workspace":
        assert payload["status"] == "error"
        assert "inside the agent workspace" in payload["message"]
        return
    assert payload["status"] == "ok"
    assert Path(payload["attachment"]["local_path"]).read_bytes() == (tmp_path / "outside" / expected_name).read_bytes()


@pytest.mark.asyncio
async def test_attachments_tool_register_attachment_unrestricted_needs_no_workspace(tmp_path: Path) -> None:
    """Unrestricted file access registers absolute paths even without an agent workspace."""
    generated_file = tmp_path / "generated.txt"
    generated_file.write_text("artifact", encoding="utf-8")
    tool = AttachmentTools(file_access="unrestricted")

    with tool_runtime_context(_tool_context(tmp_path)):
        payload = json.loads(await tool.attachment("register", path=str(generated_file)))

    assert payload["status"] == "ok"
    assert Path(payload["attachment"]["local_path"]).read_bytes() == generated_file.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_path",
    ["/etc/passwd", "~/.env", "workspace_link/secret.txt", "../outside/secret.txt"],
)
async def test_matrix_message_attachments_reject_paths_outside_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested_path: str,
) -> None:
    """matrix_message must not upload files resolved outside the agent workspace."""
    workspace = _outside_workspace_secrets(tmp_path, monkeypatch)
    ctx = _tool_context(tmp_path)

    with (
        tool_runtime_context(ctx),
        patch("mindroom.custom_tools.attachments.register_local_attachment") as mocked_register,
        patch_send_file_outcome() as mocked,
    ):
        result = json.loads(
            await MatrixMessageTools(tool_output_workspace_root=workspace).matrix_message(
                action="send",
                attachments=[requested_path],
            ),
        )

    assert result["status"] == "error"
    assert "inside the agent workspace" in result["message"]
    mocked_register.assert_not_called()
    mocked.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_attachments_require_a_workspace(tmp_path: Path) -> None:
    """Without a workspace root, matrix_message must accept only att_* IDs."""
    generated_file = tmp_path / "generated.txt"
    generated_file.write_text("artifact", encoding="utf-8")
    ctx = _tool_context(tmp_path)

    with (
        tool_runtime_context(ctx),
        patch_send_file_outcome() as mocked,
    ):
        result = json.loads(await MatrixMessageTools().matrix_message(action="send", attachments=[str(generated_file)]))

    assert result["status"] == "error"
    assert "requires an agent workspace" in result["message"]
    mocked.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_attachments_inherits_resolved_thread_scope(tmp_path: Path) -> None:
    """Attachment sends should stay in the resolved thread even when raw thread_id is absent."""
    sample_file = tmp_path / "upload.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_threaded",
        room_id="!room:localhost",
        thread_id="$thread-root:localhost",
    )
    assert attachment is not None

    ctx = _tool_context_with_thread_scope(
        tmp_path,
        thread_id=None,
        resolved_thread_id="$thread-root:localhost",
        attachment_ids=("att_threaded",),
    )

    with (
        patch_send_file_outcome() as mocked,
        tool_runtime_context(ctx),
    ):
        result = json.loads(await MatrixMessageTools().matrix_message(action="send", attachments=["att_threaded"]))

    assert result["status"] == "ok"
    assert result["thread_id"] == "$thread-root:localhost"
    ctx.conversation_reader.latest_thread_event_id.assert_awaited_once_with(
        room_id=ctx.room_id,
        thread_id="$thread-root:localhost",
        known_latest_thread_event_id=None,
    )
    assert mocked.await_args.kwargs["thread_id"] == "$thread-root:localhost"


@pytest.mark.asyncio
async def test_attachments_tool_registers_file_and_updates_runtime_context(tmp_path: Path) -> None:
    """Registering a file should make it available for matrix_message_attachments in the same context."""
    tool = AttachmentTools(tool_output_workspace_root=tmp_path)
    generated_file = tmp_path / "generated.txt"
    generated_file.write_text("artifact", encoding="utf-8")
    ctx = _tool_context(tmp_path)

    with (
        tool_runtime_context(ctx),
        patch_send_file_outcome() as mocked,
    ):
        register_payload = json.loads(await tool.attachment("register", path=str(generated_file)))
        current_context = get_tool_runtime_context()
        assert current_context is not None
        attachment_id = register_payload["attachment_id"]
        send_result = json.loads(await MatrixMessageTools().matrix_message(action="send", attachments=[attachment_id]))

    assert register_payload["status"] == "ok"
    assert register_payload["tool"] == "attachments"
    assert register_payload["attachment_id"].startswith("att_")
    assert Path(register_payload["attachment"]["local_path"]).read_text(encoding="utf-8") == "artifact"
    assert attachment_id in list_tool_runtime_attachment_ids(current_context)
    assert send_result["status"] == "ok"
    assert send_result["resolved_attachment_ids"] == [attachment_id]
    mocked.assert_awaited_once()
    assert mocked.await_args.kwargs["filename"] == "generated.txt"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "kind", "mime_prefix"),
    [("clip.wav", "audio", "audio/"), ("README", "file", None)],
)
async def test_attachments_tool_register_attachment_infers_file_metadata(
    tmp_path: Path,
    filename: str,
    kind: str,
    mime_prefix: str | None,
) -> None:
    """Registering a local path should preserve filename, MIME type, and media kind."""
    tool = AttachmentTools(tool_output_workspace_root=tmp_path)
    generated_file = tmp_path / filename
    generated_file.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    ctx = _tool_context(tmp_path)

    with tool_runtime_context(ctx):
        payload = json.loads(await tool.attachment("register", path=str(generated_file)))

    assert payload["status"] == "ok"
    assert payload["attachment"]["filename"] == filename
    assert payload["attachment"]["kind"] == kind

    attachment = load_attachment(tmp_path, payload["attachment_id"])
    assert attachment is not None
    assert attachment.filename == filename
    assert attachment.kind == kind
    if mime_prefix is None:
        assert attachment.mime_type is None
    else:
        assert attachment.mime_type is not None
        assert attachment.mime_type.startswith(mime_prefix)


@pytest.mark.asyncio
async def test_attachments_tool_register_attachment_available_after_task_boundary(tmp_path: Path) -> None:
    """Registered attachments should remain available when a later tool call runs in another task."""
    tool = AttachmentTools(tool_output_workspace_root=tmp_path)
    generated_file = tmp_path / "generated.txt"
    generated_file.write_text("artifact", encoding="utf-8")
    ctx = _tool_context(tmp_path)

    with (
        tool_runtime_context(ctx),
        patch_send_file_outcome() as mocked,
    ):
        register_payload = json.loads(await asyncio.create_task(tool.attachment("register", path=str(generated_file))))
        current_context = get_tool_runtime_context()
        assert current_context is not None
        attachment_id = register_payload["attachment_id"]
        send_result = json.loads(await MatrixMessageTools().matrix_message(action="send", attachments=[attachment_id]))

    assert register_payload["status"] == "ok"
    assert send_result["status"] == "ok"
    assert send_result["resolved_attachment_ids"] == [attachment_id]
    assert attachment_id in list_tool_runtime_attachment_ids(current_context)
    mocked.assert_awaited_once()


@pytest.mark.asyncio
async def test_matrix_message_attachments_cross_room_send_requires_authorization(tmp_path: Path) -> None:
    """Cross-room sends should reject unauthorized targets even when joined."""
    sample_file = tmp_path / "upload.txt"
    sample_file.write_text("payload", encoding="utf-8")
    attachment = register_local_attachment(
        tmp_path,
        sample_file,
        kind="file",
        attachment_id="att_authz",
    )
    assert attachment is not None

    ctx = _tool_context(tmp_path, attachment_ids=("att_authz",))
    ctx.client.rooms["!other:localhost"] = MagicMock()

    with (
        patch("mindroom.custom_tools.attachment_helpers.is_sender_allowed_for_responder", return_value=False),
        patch_send_file_outcome() as mocked,
        tool_runtime_context(ctx),
    ):
        result = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                attachments=["att_authz"],
                room_id="!other:localhost",
            ),
        )

    assert result["status"] == "error"
    assert "Not authorized" in result["message"]
    mocked.assert_not_awaited()


@pytest.mark.asyncio
async def test_matrix_message_attachments_sends_local_file_paths_by_auto_registering(tmp_path: Path) -> None:
    """Helper should auto-register local file paths and send them in the same call."""
    generated_file = tmp_path / "generated.txt"
    generated_file.write_text("artifact", encoding="utf-8")
    ctx = _tool_context(tmp_path)

    with (
        tool_runtime_context(ctx),
        patch_send_file_outcome() as mocked,
    ):
        result = json.loads(
            await MatrixMessageTools(tool_output_workspace_root=tmp_path).matrix_message(
                action="send",
                attachments=[str(generated_file)],
            ),
        )
        current_context = get_tool_runtime_context()
        assert current_context is not None

    assert result["status"] == "ok"
    assert result["resolved_attachment_ids"][0].startswith("att_")
    assert result["newly_registered_attachment_ids"] == result["resolved_attachment_ids"]
    assert result["newly_registered_attachment_ids"][0] in list_tool_runtime_attachment_ids(current_context)
    mocked.assert_awaited_once()


def test_tool_runtime_context_none_temporarily_clears_nested_scope(tmp_path: Path) -> None:
    """tool_runtime_context(None) should clear and then restore an outer context."""
    ctx = _tool_context(tmp_path, attachment_ids=("att_upload",))
    with tool_runtime_context(ctx):
        assert get_tool_runtime_context() is ctx
        with tool_runtime_context(None):
            assert get_tool_runtime_context() is None
        assert get_tool_runtime_context() is ctx


@pytest.fixture(autouse=True)
def _reset_matrix_message_rate_limit() -> None:
    MatrixMessageTools._recent_actions.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("by_path", [False, True], ids=["attachment-id", "workspace-path"])
@pytest.mark.parametrize("alt", [None, "a [cat]", r"a \[cat]", "one\ntwo"])
@pytest.mark.parametrize("filename", ["cat.png", "cat.jpg"])
async def test_inline_image_returns_embeddable_markdown(
    tmp_path: Path,
    by_path: bool,
    alt: str | None,
    filename: str,
) -> None:
    """Both send reference forms upload images and return markdown usable in a reply."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / filename
    source.write_bytes(image_bytes())
    record = register_local_attachment(
        tmp_path,
        source,
        kind="image",
        mime_type="image/png" if filename.endswith(".png") else "image/jpeg",
    )
    assert record is not None
    context = _tool_context(tmp_path, attachment_ids=(record.attachment_id,))
    context.client.rooms[context.room_id].encrypted = False
    tool = AttachmentTools(tool_output_workspace_root=workspace)
    with (
        patch(
            "mindroom.matrix.client_delivery.upload_media_bytes",
            new=AsyncMock(return_value=(nio.UploadResponse("mxc://hs/abc"), None)),
        ) as upload,
        tool_runtime_context(context),
    ):
        kwargs = {"path": filename} if by_path else {"attachment_id": record.attachment_id}
        payload = json.loads(await tool.attachment("inline_image", **kwargs, alt=alt))
    assert payload["status"] == "ok"
    assert upload.await_args.kwargs["content_type"] == "image/png"
    assert payload["attachment_id"].startswith("att_")
    assert payload["mxc_uri"] == "mxc://hs/abc"
    html = markdown_to_html(payload["markdown"])
    assert '<img src="mxc://hs/abc"' in html
    expected_alt = (alt or filename).replace("\n", " ")
    escaped_alt = expected_alt.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
    assert payload["markdown"] == f"![{escaped_alt}](mxc://hs/abc)"
    assert load_attachment(tmp_path, payload["attachment_id"]) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["non-image", "encrypted-no-e2ee", "upload-failure", "mismatched-file-url", "read-limit", "out-of-context"],
)
async def test_inline_image_rejects_unusable_media(tmp_path: Path, case: str) -> None:
    """Invalid images and unsafe uploads produce errors, never an embeddable URL."""
    source = tmp_path / ("notes.txt" if case == "non-image" else "cat.png")
    source.write_bytes(b"notes" if case == "non-image" else image_bytes())
    record = register_local_attachment(
        tmp_path,
        source,
        kind="file" if case == "non-image" else "image",
        mime_type="text/plain" if case == "non-image" else "image/png",
    )
    assert record is not None
    context = _tool_context(tmp_path, attachment_ids=() if case == "out-of-context" else (record.attachment_id,))
    context.client.rooms[context.room_id].encrypted = case in {"encrypted-no-e2ee", "mismatched-file-url"}
    if case == "encrypted-no-e2ee":
        context.client.olm = None
    upload_result = (
        MatrixDeliveryFailure(MatrixDeliveryFailureKind.UNEXPECTED_RESPONSE, "upload error")
        if case == "upload-failure"
        else ("mxc://hs/abc", {"file": {"url": "mxc://hs/other"}})
    )
    with (
        patch(
            "mindroom.custom_tools.attachments.upload_media_bytes_as_mxc_outcome",
            new=AsyncMock(return_value=upload_result),
        ) as upload,
        patch(
            "mindroom.custom_tools.attachments.MAX_IMAGE_SOURCE_BYTES",
            1 if case == "read-limit" else 20 * 1024 * 1024,
        ),
        tool_runtime_context(context),
    ):
        payload = json.loads(await AttachmentTools().attachment("inline_image", attachment_id=record.attachment_id))
    assert payload["status"] == "error"
    assert "markdown" not in payload
    if case not in {"upload-failure", "mismatched-file-url"}:
        upload.assert_not_awaited()
    if case == "encrypted-no-e2ee":
        assert "matrix_message" in payload["message"]


@pytest.mark.asyncio
async def test_inline_image_rejects_non_image_bytes(tmp_path: Path) -> None:
    """An image filename does not make arbitrary bytes safe to upload as an image."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "fake.png").write_bytes(b"not an image")
    context = _tool_context(tmp_path)
    context.client.rooms[context.room_id].encrypted = False
    with (
        patch(
            "mindroom.custom_tools.attachments.upload_media_bytes_as_mxc_outcome",
            new=AsyncMock(return_value=("mxc://hs/abc", {"url": "mxc://hs/abc"})),
        ) as upload,
        tool_runtime_context(context),
    ):
        payload = json.loads(
            await AttachmentTools(tool_output_workspace_root=workspace).attachment("inline_image", path="fake.png"),
        )
    assert payload["status"] == "error"
    assert "image" in payload["message"]
    assert "markdown" not in payload
    upload.assert_not_awaited()


@pytest.mark.asyncio
async def test_inline_image_checks_encryption_guard_before_resolving(tmp_path: Path) -> None:
    """Encrypted rooms without E2EE support must not resolve or retain a workspace file."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "cat.png").write_bytes(image_bytes())
    context = _tool_context(tmp_path)
    context.client.rooms[context.room_id].encrypted = True
    context.client.olm = None
    with (
        patch("mindroom.custom_tools.attachments._resolve_attachment_source") as resolve,
        tool_runtime_context(context),
    ):
        payload = json.loads(
            await AttachmentTools(tool_output_workspace_root=workspace).attachment("inline_image", path="cat.png"),
        )
    assert payload["status"] == "error"
    assert "matrix_message" in payload["message"]
    resolve.assert_not_called()
    assert not list_tool_runtime_attachment_ids(context)
    assert not (tmp_path / "incoming_media").exists()
    assert not (tmp_path / "attachments").exists()


@pytest.mark.asyncio
async def test_inline_image_resolves_in_worker_thread(tmp_path: Path) -> None:
    """File registration must not copy and hash bytes on the event loop."""
    context = _tool_context(tmp_path)
    context.client.rooms[context.room_id].encrypted = False

    def resolve_off_loop(*_args: object, **_kwargs: object) -> str:
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        return "test resolution error"

    with (
        patch("mindroom.custom_tools.attachments._resolve_attachment_source", side_effect=resolve_off_loop),
        tool_runtime_context(context),
    ):
        payload = json.loads(await AttachmentTools().attachment("inline_image", path="cat.png"))
    assert payload["status"] == "error"
    assert payload["message"] == "test resolution error"


@pytest.mark.asyncio
async def test_inline_image_rejects_already_encrypted_media(tmp_path: Path) -> None:
    """Runtime-only ciphertext cannot be used in a markdown image."""
    context = _tool_context(tmp_path)
    context.client.rooms[context.room_id].encrypted = False
    media = RuntimeEncryptedMediaAttachment(
        attachment_id="att_media",
        filename="cat.png",
        url="mxc://hs/abc",
        key="key",
        iv="iv",
        sha256="hash",
        mime_type="image/png",
        size=1,
    )
    register_tool_runtime_media_attachment(context, media)
    with tool_runtime_context(context):
        payload = json.loads(await AttachmentTools().attachment("inline_image", attachment_id="att_media"))
    assert payload["status"] == "error"
    assert "plaintext" in payload["message"]


@pytest.mark.asyncio
async def test_inline_image_requires_context() -> None:
    """Roomless tool calls fail without uploading."""
    payload = json.loads(await AttachmentTools().attachment("inline_image", path="cat.png"))
    assert payload["status"] == "error"


def _configure_upload_limit(
    context: ToolRuntimeContext,
    *,
    config_limit: int | None,
    upload_error: nio.UploadError | None,
) -> None:
    context.client.rooms[context.room_id].encrypted = False
    context.client.content_repository_config = AsyncMock(
        return_value=(
            nio.ContentRepositoryConfigResponse(upload_size=config_limit)
            if config_limit is not None
            else nio.ContentRepositoryConfigError("unsupported")
        ),
    )
    context.client.upload = AsyncMock(return_value=(upload_error, None))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config_limit", "upload_error", "expected_limit_fragment"),
    [
        (1024, None, "exceeds the homeserver upload limit of 1.0 KiB (M_TOO_LARGE)"),
        (
            None,
            nio.UploadError("Too large", status_code="M_TOO_LARGE", http_status=413),
            "was rejected by the homeserver as too large (M_TOO_LARGE)",
        ),
    ],
    ids=["preflight-config-limit", "server-side-m-too-large"],
)
async def test_matrix_message_attachments_surfaces_payload_too_large(
    tmp_path: Path,
    config_limit: int | None,
    upload_error: nio.UploadError | None,
    expected_limit_fragment: str,
) -> None:
    """matrix_message(action="send", attachments=...) reports size, limit, M_TOO_LARGE, and compress/split guidance."""
    oversized = tmp_path / "report.log"
    oversized.write_bytes(b"a" * 2048)
    record = register_local_attachment(tmp_path, oversized, kind="file", attachment_id="att_big")
    assert record is not None

    context = _tool_context(tmp_path, attachment_ids=(record.attachment_id,))
    _configure_upload_limit(context, config_limit=config_limit, upload_error=upload_error)
    context.client.room_send = AsyncMock()

    with tool_runtime_context(context):
        result = json.loads(
            await MatrixMessageTools().matrix_message(action="send", attachments=[record.attachment_id]),
        )

    assert result["status"] == "error"
    assert "report.log" in result["message"]
    assert "2.0 KiB" in result["message"]
    assert expected_limit_fragment in result["message"]
    assert "Compress it" in result["message"]
    assert "split it" in result["message"]
    if config_limit is not None:
        context.client.upload.assert_not_awaited()
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config_limit", "upload_error"),
    [
        (10, None),
        (None, nio.UploadError("Too large", http_status=413)),
    ],
    ids=["preflight-limit", "server-413"],
)
async def test_inline_image_surfaces_payload_too_large(
    tmp_path: Path,
    config_limit: int | None,
    upload_error: nio.UploadError | None,
) -> None:
    """inline_image returns the actionable PAYLOAD_TOO_LARGE message instead of a generic upload error."""
    source = tmp_path / "chart.png"
    source.write_bytes(image_bytes())
    record = register_local_attachment(tmp_path, source, kind="image", mime_type="image/png")
    assert record is not None

    context = _tool_context(tmp_path, attachment_ids=(record.attachment_id,))
    _configure_upload_limit(context, config_limit=config_limit, upload_error=upload_error)

    with tool_runtime_context(context):
        payload = json.loads(await AttachmentTools().attachment("inline_image", attachment_id=record.attachment_id))

    assert payload["status"] == "error"
    assert "chart.png" in payload["message"]
    assert "M_TOO_LARGE" in payload["message"]
    assert "Compress it" in payload["message"]
    if config_limit is not None:
        context.client.upload.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected_error"),
    [
        ({"action": "list", "path": "note.txt"}, "cannot be used with action='list'"),
        ({"action": "list", "view": True}, "cannot be used with action='list'"),
        ({"action": "list", "alt": "x"}, "cannot be used with action='list'"),
        ({"action": "get", "attachment_id": "att_pic", "path": "note.txt"}, "cannot be used with action='get'"),
        ({"action": "get", "attachment_id": "att_pic", "alt": "x"}, "cannot be used with action='get'"),
        (
            {"action": "get", "attachment_id": "att_pic", "view": True, "mindroom_output_path": "out.txt"},
            "view cannot be combined",
        ),
        ({"action": "get", "attachment_id": ""}, "attachment_id must be a non-empty string"),
        ({"action": "get", "attachment_id": "   "}, "attachment_id must be a non-empty string"),
        ({"action": "get", "attachment_id": "att_pic", "mindroom_output_path": ""}, "mindroom_output_path"),
        (
            {"action": "get", "attachment_id": "att_pic", "view": True, "mindroom_output_path": ""},
            "view cannot be combined",
        ),
        (
            {"action": "register", "path": "note.txt", "attachment_id": "att_pic"},
            "cannot be used with action='register'",
        ),
        ({"action": "register", "path": "note.txt", "view": True}, "cannot be used with action='register'"),
        ({"action": "register", "path": "note.txt", "alt": "x"}, "cannot be used with action='register'"),
        ({"action": "register", "path": ""}, "path must be a non-empty string"),
        ({"action": "register", "path": "   "}, "path must be a non-empty string"),
        ({"action": "inline_image"}, "requires either attachment_id or path"),
        ({"action": "inline_image", "attachment_id": "att_pic", "path": "note.txt"}, "not both"),
        ({"action": "inline_image", "path": "note.txt", "view": True}, "cannot be used with action='inline_image'"),
        ({"action": "inline_image", "attachment_id": "", "path": ""}, "requires either attachment_id or path"),
        ({"action": "inline_image", "attachment_id": "   ", "path": "  "}, "requires either attachment_id or path"),
        ({"action": "inline_image", "attachment_id": ""}, "attachment_id must be a non-empty string"),
        ({"action": "inline_image", "path": "   "}, "path must be a non-empty string"),
    ],
)
async def test_attachment_rejects_invalid_and_irrelevant_params_before_side_effects(
    tmp_path: Path,
    kwargs: dict[str, object],
    expected_error: str,
) -> None:
    """Each attachment action rejects irrelevant, conflicting, or blank required params before side effects."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "note.txt").write_text("hello", encoding="utf-8")
    pic = workspace / "pic.png"
    pic.write_bytes(image_bytes())
    record = register_local_attachment(tmp_path, pic, kind="image", mime_type="image/png", attachment_id="att_pic")
    assert record is not None
    context = _tool_context(tmp_path, attachment_ids=(record.attachment_id,))
    tool = AttachmentTools(tool_output_workspace_root=workspace)
    before_storage = sorted((tmp_path / "attachments").rglob("*"))
    before_workspace = sorted(workspace.rglob("*"))

    with tool_runtime_context(context):
        payload = json.loads(await tool.attachment(**kwargs))  # type: ignore[arg-type]

    assert payload["status"] == "error", kwargs
    assert expected_error in payload["message"], payload
    assert list_tool_runtime_attachment_ids(context) == [record.attachment_id]
    assert sorted((tmp_path / "attachments").rglob("*")) == before_storage
    assert sorted(workspace.rglob("*")) == before_workspace


@pytest.mark.asyncio
async def test_inline_image_strictly_separates_attachment_id_and_path(tmp_path: Path) -> None:
    """inline_image never treats an invalid attachment_id as a workspace path, and registers att_* filenames by path."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "cat.png").write_bytes(image_bytes())
    (workspace / "att_chart.png").write_bytes(image_bytes())
    context = _tool_context(tmp_path, attachment_ids=())
    context.client.rooms[context.room_id].encrypted = False
    tool = AttachmentTools(tool_output_workspace_root=workspace)

    with (
        patch(
            "mindroom.matrix.client_delivery.upload_media_bytes",
            new=AsyncMock(return_value=(nio.UploadResponse("mxc://hs/att-file"), None)),
        ) as upload,
        tool_runtime_context(context),
    ):
        # Passing a workspace filename as attachment_id must fail as an unknown context ID, never open the file.
        by_bad_id = json.loads(await tool.attachment("inline_image", attachment_id="cat.png"))
        assert by_bad_id["status"] == "error"
        assert "not available in this context" in by_bad_id["message"]
        upload.assert_not_awaited()

        # Passing an att_* filename via path must register and upload it as a workspace file.
        by_att_filename = json.loads(await tool.attachment("inline_image", path="att_chart.png", alt="Chart"))
        assert by_att_filename["status"] == "ok"
        assert by_att_filename["markdown"] == "![Chart](mxc://hs/att-file)"
        upload.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "reads"),
    [
        (MAX_IMAGE_SOURCE_BYTES, [call(IMAGE_HEADER_BYTES), call(MAX_IMAGE_SOURCE_BYTES + 1)]),
        (MAX_IMAGE_SOURCE_BYTES + 1, [call(IMAGE_HEADER_BYTES)]),
        (RETAINED_MEDIA_MAX_BYTES + 1, []),
    ],
    ids=["bounded-image-body", "reject-after-header", "reject-before-header"],
)
async def test_video_attachment_view_caps_mislabeled_image_before_body_read(
    tmp_path: Path,
    size: int,
    reads: list[object],
) -> None:
    """A video-labeled PNG uses the image cap, without allocating a body to check its size."""
    png = image_bytes()
    source = tmp_path / "clip.mp4"
    source.write_bytes(png)
    scope = _tool_context(tmp_path, attachment_ids=("att_mislabeled",))
    assert (
        register_local_attachment(
            tmp_path,
            source,
            kind="video",
            attachment_id="att_mislabeled",
            mime_type="video/mp4",
            room_id=scope.room_id,
            thread_id=scope.resolved_thread_id,
        )
        is not None
    )
    reader = MagicMock()
    reader.__enter__.return_value = reader
    reader.read.side_effect = lambda count: png[:count]
    with patch("mindroom.custom_tools.attachments.os", wraps=os) as reader_os, tool_runtime_context(scope):
        reader_os.fstat.return_value = SimpleNamespace(st_size=size)
        reader_os.fdopen.return_value = reader
        result = await AttachmentTools().attachment("get", attachment_id="att_mislabeled", view=True)
    assert reader.read.call_args_list == reads
    if size > MAX_IMAGE_SOURCE_BYTES:
        assert isinstance(result, str)
        assert "exceeds media viewing size limit" in json.loads(result)["message"]
    else:
        assert isinstance(result, ToolValue)
        assert len(result.images) == 1
        assert not result.videos


@pytest.mark.asyncio
async def test_repeated_attachment_video_views_share_a_batch_without_losing_references(tmp_path: Path) -> None:
    """Two scoped reads keep the same attachment id and admit both slots of the joined tool media message."""
    scope = _tool_context(tmp_path, attachment_ids=("att_repeat",))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"synthetic video")
    assert (
        register_local_attachment(
            tmp_path,
            clip,
            kind="video",
            attachment_id="att_repeat",
            room_id=scope.room_id,
            thread_id=scope.resolved_thread_id,
        )
        is not None
    )
    params = {"action": "get", "attachment_id": "att_repeat", "view": True}
    output = [
        {
            "type": "function_call",
            "id": f"fc_{index}",
            "call_id": f"call_{index}",
            "name": "attachment",
            "arguments": json.dumps(params),
            "status": "completed",
        }
        for index in range(2)
    ]
    wire = Wire(
        *(
            streamed_reply({"object": "response", "id": f"resp_{index}", "status": "completed", "output": items})
            for index, items in enumerate((output, []))
        ),
    )
    model = video_adapter(tmp_path, wire.respond, "video-attachment-model")
    tools = AttachmentTools()
    spec = AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=(toolkit(tools.attachment),))
    with tool_runtime_context(scope):
        _, record = await collect(
            run_agent(
                spec,
                [Message(role="user", content="Open the attachment twice")],
                ctx=context(),
                persist=None,
                request_template=ModelRequest(messages=()),
            ),
        )

    assert len(wire.requests) == 2
    follow_up = wire.body(1)
    assert [video.id for message in record.messages for video in message.videos or ()] == ["att_repeat"] * 2
    parts = follow_up["input"][-1]["content"]
    assert isinstance(parts, list)
    assert len({part["video_id"] for part in parts if part["type"] == "input_video_reference"}) == 2
    assert "Not sent:" not in json.dumps(follow_up)


@pytest.mark.asyncio
async def test_video_views_share_a_snapshot_limit_across_batches_and_save(
    store: ConversationStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel calls cannot overfill a live run, and its receipts survive without the completed video snapshots."""
    monkeypatch.setattr(video_snapshots, "_MAX_VIDEO_SNAPSHOT_BYTES", 64)
    scope = _tool_context(tmp_path, attachment_ids=("att_clip",))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"v" * 32)
    (tmp_path / "extra.mp4").write_bytes(b"x" * 32)
    (tmp_path / "chart.png").write_bytes(image_bytes())
    assert register_local_attachment(
        tmp_path,
        clip,
        kind="video",
        attachment_id="att_clip",
        room_id=scope.room_id,
        thread_id=scope.resolved_thread_id,
    )

    def call(index: int, name: str, **arguments: object) -> dict[str, object]:
        return {
            "type": "function_call",
            "id": f"fc_{index}",
            "call_id": f"call_{index}",
            "name": name,
            "arguments": json.dumps(arguments),
            "status": "completed",
        }

    batches = (
        [call(0, "view_file", path="clip.mp4")],
        [
            call(1, "attachment", action="get", attachment_id="att_clip", view=True),
            call(2, "view_file", path="extra.mp4"),
        ],
        [call(3, "view_file", path="clip.mp4"), call(4, "view_file", path="chart.png")],
        [],
    )
    wire = Wire(
        *(
            streamed_reply({"object": "response", "id": f"resp_{index}", "status": "completed", "output": items})
            for index, items in enumerate(batches)
        ),
    )
    model = video_adapter(tmp_path, wire.respond, "video-attachment-model")
    tools = AttachmentTools(tool_output_workspace_root=tmp_path)
    spec = AgentSpec(
        id="code",
        name="Code",
        model=model,
        system_messages=(),
        toolkits=(toolkit(tools.attachment, tools.view_file),),
    )
    session = ConversationSession(session_id="session-1", kind="agent", owner_id=spec.id)
    with tool_runtime_context(scope):
        _, record = await collect(
            run_agent(
                spec,
                [Message(role="user", content="Review the videos and image")],
                ctx=dataclasses.replace(context(), session=session),
                persist=persist_to(store, session),
                request_template=ModelRequest(messages=()),
            ),
        )

    stored = store.get_run(record.run_id)
    assert stored is not None
    first, second = [video.content for message in record.messages for video in message.videos or ()]
    assert first == b"v" * 32
    assert second in {b"v" * 32, b"x" * 32}
    assert not any(message.videos for message in stored.messages)
    assert [image.content for message in stored.messages for image in message.images or ()] == [image_bytes()]
    receipts = [json.loads(message.content or "{}") for message in stored.messages if message.role == "tool"]
    refused = [
        receipt["message"]
        for receipt in receipts
        if receipt.get("view_status") == "error" or receipt.get("status") == "error"
    ]
    assert len(refused) == 2
    assert all("video snapshot limit" in message for message in refused)


def _bulk_attachment_context(tmp_path: Path) -> tuple[ToolRuntimeContext, list[str], bytes]:
    from mindroom.config.models import DefaultsConfig  # noqa: PLC0415

    sample_file = tmp_path / "binary-payload.bin"
    raw_bytes = b"\x00\x01\x02PNG_RAW_BYTES" * 40
    sample_file.write_bytes(raw_bytes)
    attachment_ids: list[str] = []
    for idx in range(6):
        record = register_local_attachment(
            tmp_path,
            sample_file,
            kind="file",
            attachment_id=f"att_bulk_{idx}",
            filename=f"very-long-attachment-filename-{idx}-" + ("x" * 60) + ".bin",
        )
        assert record is not None
        attachment_ids.append(record.attachment_id)
    base_context = _tool_context(tmp_path, attachment_ids=tuple(attachment_ids))
    small_threshold_config = base_context.config.model_copy(
        update={"defaults": DefaultsConfig(tool_output_auto_save_threshold_bytes=120)},
    )
    return dataclasses.replace(base_context, config=small_threshold_config), attachment_ids, raw_bytes


@pytest.mark.asyncio
async def test_attachment_list_auto_saves_large_result_while_get_redirect_keeps_raw_bytes(tmp_path: Path) -> None:
    """Attachment list supports output-file redirect and auto-save while get keeps binary saves."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    context, attachment_ids, raw_bytes = _bulk_attachment_context(tmp_path)
    tool = AttachmentTools(
        runtime_paths=context.runtime_paths,
        runtime_config=context.config,
        tool_output_workspace_root=workspace,
    )

    with tool_runtime_context(context):
        manifest_result = await tool.attachment("list", mindroom_output_path="manifest.json")
        assert isinstance(manifest_result, dict)
        manifest_receipt = manifest_result["mindroom_tool_output"]
        assert isinstance(manifest_receipt, dict)
        assert manifest_receipt["status"] == "saved_to_file"
        assert manifest_receipt["path"] == "manifest.json"
        assert json.loads((workspace / "manifest.json").read_text(encoding="utf-8"))["attachment_ids"] == attachment_ids

        list_result = await tool.attachment("list")
        assert isinstance(list_result, dict)
        receipt = list_result["mindroom_tool_output"]
        assert isinstance(receipt, dict)
        assert receipt["status"] == "saved_to_file"
        assert receipt["auto_saved"] is True
        assert receipt["threshold_bytes"] == 120
        saved_payload = json.loads((workspace / str(receipt["path"])).read_text(encoding="utf-8"))
        assert saved_payload["attachment_ids"] == attachment_ids

        get_result = await tool.attachment("get", attachment_id="att_bulk_0", mindroom_output_path="out/data.bin")
        assert isinstance(get_result, str)
        get_payload = json.loads(get_result)
        assert get_payload["status"] == "ok"
        assert get_payload["mindroom_tool_output"]["format"] == "binary"
        assert (workspace / "out/data.bin").read_bytes() == raw_bytes


@pytest.mark.asyncio
async def test_attachment_output_files_worker_and_no_workspace_behavior(tmp_path: Path) -> None:
    """Attachment list errors cleanly without a workspace and auto-saves in worker mode while get transfers bytes."""
    context, _attachment_ids, raw_bytes = _bulk_attachment_context(tmp_path)

    no_ws_tool = AttachmentTools(runtime_paths=context.runtime_paths, runtime_config=context.config)
    with tool_runtime_context(context):
        no_ws_err = await no_ws_tool.attachment("list", mindroom_output_path="manifest.json")
        assert isinstance(no_ws_err, str)
        no_ws_payload = json.loads(no_ws_err)
        assert no_ws_payload["status"] == "error"
        assert "mindroom_output_path requires an agent workspace" in no_ws_payload["message"]

    worker_workspace = tmp_path / "worker-workspace"
    worker_workspace.mkdir()
    worker_tool = AttachmentTools(
        runtime_paths=context.runtime_paths,
        runtime_config=context.config,
        worker_target=_shared_worker_target(),
        tool_output_workspace_root=worker_workspace,
        workspace_in_worker=True,
    )
    with (
        tool_runtime_context(context),
        patch(
            "mindroom.custom_tools.attachments.save_attachment_to_worker",
            return_value=SimpleNamespace(worker_path="out/worker.bin", size_bytes=len(raw_bytes), sha256="sha256"),
        ) as mocked_save,
    ):
        worker_redirect = await worker_tool.attachment("list", mindroom_output_path="manifest.json")
        assert isinstance(worker_redirect, str)
        worker_redirect_payload = json.loads(worker_redirect)
        assert worker_redirect_payload["status"] == "error"
        assert (
            worker_redirect_payload["message"]
            == "mindroom_output_path is only supported for action='get' when tools run in a worker."
        )
        assert list(worker_workspace.iterdir()) == []

        worker_list = await worker_tool.attachment("list")
        assert isinstance(worker_list, dict)
        worker_receipt = worker_list["mindroom_tool_output"]
        assert isinstance(worker_receipt, dict)
        assert worker_receipt["status"] == "saved_to_file"
        assert worker_receipt["auto_saved"] is True
        assert (worker_workspace / str(worker_receipt["path"])).exists()

        worker_get = await worker_tool.attachment(
            "get",
            attachment_id="att_bulk_0",
            mindroom_output_path="out/worker.bin",
        )
        assert isinstance(worker_get, str)
        assert json.loads(worker_get)["attachment"]["save_path"] == "out/worker.bin"
        mocked_save.assert_called_once()


@pytest.mark.asyncio
async def test_attachment_treats_blank_irrelevant_optional_params_as_unset(tmp_path: Path) -> None:
    """Empty/whitespace irrelevant optional parameters are treated as unset across all 4 actions."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    note = workspace / "note.txt"
    note.write_text("hello", encoding="utf-8")
    pic = workspace / "pic.png"
    pic.write_bytes(image_bytes())
    record = register_local_attachment(tmp_path, pic, kind="image", mime_type="image/png", attachment_id="att_pic")
    assert record is not None
    context = _tool_context(tmp_path, attachment_ids=(record.attachment_id,))
    context.client.rooms[context.room_id].encrypted = False
    tool = AttachmentTools(tool_output_workspace_root=workspace)

    with (
        patch(
            "mindroom.matrix.client_delivery.upload_media_bytes",
            new=AsyncMock(return_value=(nio.UploadResponse("mxc://hs/blank-opt"), None)),
        ),
        tool_runtime_context(context),
    ):
        list_ok = json.loads(
            await tool.attachment("list", attachment_id="  ", path="", alt="   ", mindroom_output_path=""),
        )
        assert list_ok["status"] == "ok"
        assert list_ok["attachment_ids"] == ["att_pic"]

        get_ok = json.loads(await tool.attachment("get", attachment_id="att_pic", path="", alt="  "))
        assert get_ok["status"] == "ok"
        assert get_ok["attachment_id"] == "att_pic"

        reg_ok = json.loads(
            await tool.attachment("register", path="note.txt", attachment_id="", alt=" ", mindroom_output_path="  "),
        )
        assert reg_ok["status"] == "ok"

        inline_by_id = json.loads(
            await tool.attachment("inline_image", attachment_id="att_pic", path="", alt="", mindroom_output_path=" "),
        )
        assert inline_by_id["status"] == "ok"

        inline_by_path = json.loads(
            await tool.attachment("inline_image", attachment_id="  ", path="pic.png", mindroom_output_path=""),
        )
        assert inline_by_path["status"] == "ok"
