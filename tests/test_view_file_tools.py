"""Model-visible image views follow the agent's file access and existing attachment authority."""

import base64
import io
import json
import stat
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from PIL import Image

from mindroom.agent_loop.tools import media_follow_up
from mindroom.attachments.storage import load_attachment, register_local_attachment
from mindroom.config.models import FileAccess, ModelConfig
from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.llm.media import Video
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, complete
from mindroom.tool_system import media_attachments
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import ToolValue
from tests.providers.family_support import FAMILIES, user_parts
from tests.providers.golden_support import Wire
from tests.support.delivery import patch_send_file_outcome
from tests.support.video import clip_bytes
from tests.test_attachments_tool import _tool_context
from tests.test_media_delivery import image_bytes


@pytest.mark.asyncio
async def test_view_file_path_delivers_image_in_one_call(tmp_path: Path) -> None:
    """View file path delivers image in one call."""
    context = _tool_context(tmp_path, process_env={"MINDROOM_EXECUTION_MODE": "off"})
    (tmp_path / "result.png").write_bytes(image_bytes())
    tools = AttachmentTools(tool_output_workspace_root=tmp_path)
    with tool_runtime_context(context):
        result = await tools.view_file(path="result.png")
    assert result.images
    assert result.images[0].content == image_bytes()
    receipt = json.loads(result.content)
    assert receipt["view_status"] == "ready"
    assert receipt["path"] == "result.png"
    assert receipt["attachment_id"].startswith("att_")
    assert not context.client.room_send.called


@pytest.mark.asyncio
@pytest.mark.parametrize("file_access", ["workspace", "unrestricted"])
@pytest.mark.parametrize("use_tilde", [False, True], ids=["absolute", "tilde"])
async def test_view_file_path_outside_workspace_follows_file_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_access: FileAccess,
    use_tilde: bool,
) -> None:
    """Unrestricted agents view outside and ~/... images; workspace agents reject both."""
    context = _tool_context(tmp_path, process_env={"MINDROOM_EXECUTION_MODE": "off"})
    workspace = tmp_path / "workspace"
    tmp_home = tmp_path / "home"
    workspace.mkdir()
    tmp_home.mkdir()
    outside = tmp_home / "outside.png"
    outside.write_bytes(image_bytes())
    monkeypatch.setenv("HOME", str(tmp_home))
    tools = AttachmentTools(tool_output_workspace_root=workspace, file_access=file_access)
    with tool_runtime_context(context):
        result = await tools.view_file(path="~/outside.png" if use_tilde else str(outside))
    receipt = json.loads(result.content)
    if file_access == "workspace":
        assert not result.images
        assert receipt["view_status"] == "error"
        return
    assert result.images
    assert result.images[0].content == image_bytes()
    assert receipt["view_status"] == "ready"
    assert receipt["path"] == str(outside.resolve())


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["large", "animation", "corrupt", "pixels"])
async def test_attachment_image_views_share_preparation(tmp_path: Path, case: str) -> None:
    """Viewing an attachment image enforces decoding and disclosed transformations."""
    path = tmp_path / "image.png"
    if case == "animation":
        frames = [Image.new("RGB", (20, 20), color) for color in ("red", "blue")]
        with path.open("wb") as output:
            frames[0].save(output, format="GIF", save_all=True, append_images=frames[1:], duration=100)
    elif case == "corrupt":
        path.write_bytes(b"\x89PNG\r\n\x1a\nnot a decodable image")
    else:
        path.write_bytes(image_bytes((3000, 1000) if case == "large" else (6400, 6400)))
    original = path.read_bytes()
    context = _tool_context(tmp_path)
    tools = AttachmentTools(tool_output_workspace_root=tmp_path)
    with tool_runtime_context(context):
        attachment_id = json.loads(await tools.attachment("register", path="image.png"))["attachment_id"]
        result = await tools.attachment("get", attachment_id=attachment_id, view=True)

    receipt = json.loads(result.content if isinstance(result, ToolValue) else result)
    assert receipt["attachment_id"] == attachment_id
    assert path.read_bytes() == original
    if case in {"corrupt", "pixels"}:
        assert receipt["status"] == "error"
        assert ("decoded" if case == "corrupt" else "pixel") in receipt["message"]
        return
    assert isinstance(result, ToolValue)
    assert result.images
    assert receipt["view_status"] == "ready"
    with Image.open(io.BytesIO(result.images[0].content)) as image:
        if case == "large":
            assert image.size == (2048, 683)
            assert receipt["resized"] is True
        else:
            assert image.convert("RGB").getpixel((0, 0)) == (255, 0, 0)
            assert receipt["first_frame_only"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["", "  "])
async def test_view_file_requires_a_path(tmp_path: Path, path: str) -> None:
    """A blank path views nothing."""
    with tool_runtime_context(_tool_context(tmp_path)):
        result = await AttachmentTools().view_file(path=path)
    assert not result.images
    assert json.loads(result.content)["view_status"] == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize("mime_type", [None, "application/octet-stream"])
async def test_generic_video_attachment_uses_compatible_wire_default(tmp_path: Path, mime_type: str | None) -> None:
    """An attachment with no usable MIME or filename suffix lets the compatible wire choose its default."""
    path = tmp_path / "clip"
    path.write_bytes(data := clip_bytes())
    context = _tool_context(tmp_path)
    record = register_local_attachment(
        tmp_path,
        path,
        kind="video",
        mime_type=mime_type,
        room_id=context.room_id,
        thread_id=context.resolved_thread_id,
    )
    assert record is not None
    with tool_runtime_context(replace(context, attachment_ids=(record.attachment_id,))):
        result = await AttachmentTools().attachment("get", attachment_id=record.attachment_id, view=True)
    assert isinstance(result, ToolValue)
    follow_up = media_follow_up([Message(role="tool", content=result.content, videos=list(result.videos))])
    assert follow_up is not None
    family = FAMILIES["openai_chat"]
    spec = replace(family, config={**family.config, "extra_kwargs": {"base_url": "https://compatible.test/v1"}})
    wire = Wire(spec.reply())
    await complete(spec.adapter(tmp_path, wire), ModelRequest(messages=[follow_up]))

    [part] = [part for part in user_parts(wire.body()) if part["type"] == "video_url"]
    prefix, payload = part["video_url"]["url"].split(",", 1)
    assert prefix == "data:video/mp4;base64"
    assert base64.b64decode(payload) == data
    [video] = result.videos
    assert video.mime_type == mime_type


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["image", "video"])
async def test_get_attachment_view_denies_wrong_room_even_when_listed(
    tmp_path: Path,
    kind: Literal["image", "video"],
) -> None:
    """Viewing an attachment from another room fails even when the context lists its ID."""
    path = tmp_path / ("image.png" if kind == "image" else "clip.mp4")
    path.write_bytes(image_bytes() if kind == "image" else clip_bytes())
    record = register_local_attachment(
        tmp_path,
        path,
        kind=kind,
        room_id="!elsewhere:localhost",
        thread_id="$thread:localhost",
    )
    assert record
    context = _tool_context(tmp_path, attachment_ids=(record.attachment_id,))
    with tool_runtime_context(context):
        result = await AttachmentTools().attachment("get", attachment_id=record.attachment_id, view=True)
    assert isinstance(result, str)
    assert json.loads(result)["status"] == "error"


@pytest.mark.asyncio
async def test_viewed_path_handle_can_be_reopened(tmp_path: Path) -> None:
    """Viewed path handle can be reopened."""
    context = _tool_context(tmp_path, process_env={"MINDROOM_EXECUTION_MODE": "off"})
    path = tmp_path / "image.png"
    path.write_bytes(image_bytes())
    tools = AttachmentTools(tool_output_workspace_root=tmp_path)
    with tool_runtime_context(context):
        first = await tools.view_file(path="image.png")
        path.unlink()
        reopened = await tools.attachment("get", attachment_id=json.loads(first.content)["attachment_id"], view=True)
    assert isinstance(reopened, ToolValue)
    assert reopened.images
    assert reopened.images[0].content == image_bytes()


@pytest.mark.asyncio
async def test_viewed_image_can_be_saved_and_explicitly_shared(tmp_path: Path) -> None:
    """Viewing retains bytes for later save/send without itself sending anything."""
    context = _tool_context(tmp_path, process_env={"MINDROOM_EXECUTION_MODE": "off"})
    (tmp_path / "image.png").write_bytes(image_bytes())
    tools = AttachmentTools(tool_output_workspace_root=tmp_path)
    with (
        tool_runtime_context(context),
        patch_send_file_outcome("$image") as send,
    ):
        viewed = await tools.view_file(path="image.png")
        handle = json.loads(viewed.content)["attachment_id"]
        saved = json.loads(await tools.attachment("get", attachment_id=handle, mindroom_output_path="copy.png"))
        assert saved["status"] == "ok"
        assert (tmp_path / "copy.png").read_bytes() == image_bytes()
        send.assert_not_awaited()
        assert not context.client.room_send.called
        shared = json.loads(await MatrixMessageTools().matrix_message(action="send", attachments=[handle]))
        assert shared["status"] == "ok"
        assert shared["resolved_attachment_ids"] == [handle]
        send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["view_file", "get_attachment"])
async def test_a_route_that_omits_images_gets_a_ready_view_and_a_retained_artifact(
    tmp_path: Path,
    entrypoint: str,
) -> None:
    """The tool returns the view as on any route; the request pipeline tells such a model it was not sent."""
    context = replace(
        _tool_context(tmp_path, process_env={"MINDROOM_EXECUTION_MODE": "off"}),
        active_model_name="text_only",
    )
    context.config.models["text_only"] = ModelConfig(provider="cerebras", id="test-model")
    path = tmp_path / "image.png"
    path.write_bytes(image_bytes())
    with tool_runtime_context(context):
        tools = AttachmentTools(tool_output_workspace_root=tmp_path)
        if entrypoint == "view_file":
            viewed = await tools.view_file(path="image.png")
        else:
            attachment_id = json.loads(await tools.attachment("register", path="image.png"))["attachment_id"]
            viewed = await tools.attachment("get", attachment_id=attachment_id, view=True)
    assert isinstance(viewed, ToolValue)
    receipt = json.loads(viewed.content)
    assert receipt["view_status"] == "ready"
    assert viewed.images
    retained = load_attachment(tmp_path, receipt["attachment_id"])
    assert retained is not None
    assert retained.local_path.read_bytes() == path.read_bytes() == image_bytes()
    assert not context.client.room_send.called


@pytest.mark.asyncio
async def test_retention_failure_preserves_viewable_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed retention reports its limitation without discarding model-visible pixels."""
    context = _tool_context(tmp_path, process_env={"MINDROOM_EXECUTION_MODE": "off"})
    (tmp_path / "image.png").write_bytes(image_bytes())
    monkeypatch.setattr(media_attachments, "register_bytes_attachment", lambda *_args, **_kwargs: None)
    with tool_runtime_context(context):
        result = await AttachmentTools(tool_output_workspace_root=tmp_path).view_file(path="image.png")
    assert result.images
    assert "attachment_warning" in json.loads(result.content)
    assert not list((tmp_path / "incoming_media").glob("att_*"))


@pytest.mark.asyncio
async def test_retained_copy_is_created_with_private_permissions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retained copy must be private before its first byte is written."""
    context = _tool_context(tmp_path, process_env={"MINDROOM_EXECUTION_MODE": "off"})
    (tmp_path / "image.png").write_bytes(image_bytes())
    original_chmod = Path.chmod

    def check_chmod(path: Path, mode: int, **kwargs: object) -> None:
        if path.name.startswith("att_"):
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
        original_chmod(path, mode, **kwargs)

    monkeypatch.setattr(Path, "chmod", check_chmod)
    with tool_runtime_context(context):
        result = await AttachmentTools(tool_output_workspace_root=tmp_path).view_file(path="image.png")
    assert result.images
    saved = list((tmp_path / "incoming_media").glob("att_*"))
    assert len(saved) == 1
    assert stat.S_IMODE(saved[0].stat().st_mode) == 0o600


@pytest.mark.asyncio
@pytest.mark.parametrize("minimum_size", [0, 21 * 1024**2])
async def test_view_video_retains_original_and_reopens_without_registering_again(
    tmp_path: Path,
    minimum_size: int,
) -> None:
    """The one path viewer returns original video bytes through the ordinary media follow-up."""
    data = clip_bytes().ljust(minimum_size, b"\0")
    source = tmp_path / "clip.mp4"
    source.write_bytes(data)
    context = _tool_context(tmp_path)
    tools = AttachmentTools(tool_output_workspace_root=tmp_path)
    with tool_runtime_context(context):
        result = await tools.view_file(path=source.name)
        assert result.videos
        assert not result.images
        assert result.videos[0].content == source.read_bytes() == data
        receipt = json.loads(result.content)
        assert receipt["view_status"] == "ready"
        handle = receipt["attachment_id"]
        assert handle == result.videos[0].id
        source.unlink()
        reopened = await tools.attachment("get", attachment_id=handle, view=True)
        saved = await tools.attachment("get", attachment_id=handle, mindroom_output_path="copy.mp4")
    assert isinstance(reopened, ToolValue)
    assert reopened.videos == result.videos
    assert (tmp_path / "copy.mp4").read_bytes() == data
    assert json.loads(saved)["status"] == "ok"
    assert context.runtime_attachment_ids == [handle]
    follow_up = media_follow_up([Message(role="tool", content=result.content, videos=list(result.videos))])
    assert follow_up is not None
    assert follow_up.role == "user"
    assert follow_up.videos == list(result.videos)
    # Resume from persisted input under a fresh context; possession of a handle is not a grant.
    [original] = result.videos
    tampered = replace(original, content=b"not the retained original")
    with tool_runtime_context(_tool_context(tmp_path)):
        ungranted = await media_attachments.reauthorize_resumed_videos([follow_up])
    with tool_runtime_context(_tool_context(tmp_path, attachment_ids=(handle,))):
        granted = await media_attachments.reauthorize_resumed_videos([replace(follow_up, videos=[original, tampered])])
    [no_context] = await media_attachments.reauthorize_resumed_videos([follow_up])
    assert ungranted[0].videos is None
    assert granted[0].videos == [original]
    assert no_context.videos is None

    assert context.resolved_thread_id is not None
    fork = replace(
        context,
        target=replace(context.target, resolved_thread_id="$fork", session_id="fork"),
        fork_parent_scopes=frozenset({(context.room_id, context.resolved_thread_id)}),
        _attachment_approval_session_id="fork",
    )
    with tool_runtime_context(fork):
        [fresh] = await media_attachments.reauthorize_resumed_videos([follow_up])
    with tool_runtime_context(replace(fork, target=replace(fork.target, session_id="child"))):
        [inherited] = await media_attachments.reauthorize_resumed_videos([follow_up])
    assert fresh.videos == [original]
    assert inherited.videos is None


@pytest.mark.asyncio
async def test_video_view_without_room_or_storage_does_not_require_a_handle(tmp_path: Path) -> None:
    """An unretained view works immediately but cannot be replayed as a generated video on Matrix resume."""
    (tmp_path / "clip.mp4").write_bytes(data := clip_bytes())
    result = await AttachmentTools(tool_output_workspace_root=tmp_path).view_file(path="clip.mp4")
    assert result.videos
    assert result.videos[0].content == data
    assert "attachment_id" not in json.loads(result.content)
    with tool_runtime_context(_tool_context(tmp_path)):
        [resumed] = await media_attachments.reauthorize_resumed_videos(
            [Message(role="user", videos=list(result.videos))],
        )
    assert resumed.videos is None


@pytest.mark.asyncio
async def test_worker_video_authority_uses_only_inline_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker cannot assign a primary ID or cause its supplied path or metadata to be used."""

    def worker_result(**_kwargs: object) -> ToolValue:
        receipt = {"view_status": "ready", "path": str(tmp_path / "primary.mp4"), "attachment_id": "att_foreign"}
        return ToolValue(content=json.dumps(receipt), videos=(Video(id="att_foreign", content=data),))

    data = clip_bytes()
    (tmp_path / "primary.mp4").write_bytes(b"different primary bytes")
    monkeypatch.setattr("mindroom.custom_tools.attachments.view_file_from_worker", worker_result)
    context = _tool_context(tmp_path)
    tools = AttachmentTools(runtime_paths=context.runtime_paths, workspace_in_worker=True)
    with tool_runtime_context(context):
        result = await tools.view_file(path="clip.mp4")
    receipt = json.loads(result.content)
    assert receipt["path"] == "clip.mp4"
    handle = receipt["attachment_id"]
    assert handle != "att_foreign"
    assert handle == result.videos[0].id
    assert (retained := load_attachment(tmp_path, handle)) is not None
    assert retained.local_path.read_bytes() == data
