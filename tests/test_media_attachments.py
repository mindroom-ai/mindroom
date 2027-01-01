"""Tool image retention confines writes and registration to authorized storage."""

import dataclasses
import json
import os
from pathlib import Path

import pytest

from mindroom.attachments.storage import register_local_attachment
from mindroom.config.models import ModelConfig
from mindroom.llm.media import Video
from mindroom.media_delivery import image_result
from mindroom.tool_system.media_attachments import finalize_tool_media, reusable_inline_video_attachment
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.test_attachments_tool import _tool_context
from tests.test_media_delivery import image_bytes


@pytest.mark.parametrize("directory", ["incoming_media", "attachments"])
def test_retention_rejects_symlinked_storage_directory(tmp_path: Path, directory: str) -> None:
    """Neither image nor metadata persistence may follow an outside directory link."""
    storage = tmp_path / "storage"
    storage.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (storage / directory).symlink_to(outside, target_is_directory=True)

    with tool_runtime_context(_tool_context(storage)):
        result = finalize_tool_media(image_result(image_bytes(), metadata={}))

    receipt = json.loads(result.content)
    assert result.images
    assert "attachment_warning" in receipt
    assert "attachment_id" not in receipt
    assert list(outside.iterdir()) == []
    assert not list((storage / "attachments").glob("*.json"))


def test_retention_rejects_parent_swap_before_registration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A swap after opening the image cannot register replacement bytes outside storage."""
    storage = tmp_path / "storage"
    media = storage / "incoming_media"
    media.mkdir(parents=True)
    original_media = storage / "original-media"
    outside = tmp_path / "outside"
    outside.mkdir()
    original_open = os.open
    swapped = False

    def swap_parent(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal swapped
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if flags & os.O_CREAT and not swapped:
            swapped = True
            media.rename(original_media)
            media.symlink_to(outside, target_is_directory=True)
            if str(path).endswith(".png"):
                (outside / Path(path).name).write_bytes(b"outside replacement")
        return descriptor

    monkeypatch.setattr(os, "open", swap_parent)

    with tool_runtime_context(_tool_context(storage)):
        result = finalize_tool_media(image_result(image_bytes(), metadata={}))

    assert swapped
    receipt = json.loads(result.content)
    assert result.images
    assert "attachment_warning" in receipt
    assert "attachment_id" not in receipt
    assert not list((storage / "attachments").glob("*.json"))
    assert list(original_media.iterdir()) == []
    assert all(path.read_bytes() == b"outside replacement" for path in outside.iterdir())


def test_retention_rejects_parent_swap_during_metadata_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A final publication race cannot expose a handle resolving through a replacement parent."""
    media = tmp_path / "incoming_media"
    media.mkdir()
    original_media = tmp_path / "original-media"
    outside = tmp_path / "outside"
    outside.mkdir()
    original_replace = os.replace

    def swap_on_publication(
        source: str | Path,
        destination: str | Path,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        original_replace(source, destination, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
        if str(destination).endswith(".json"):
            media.rename(original_media)
            media.symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(os, "replace", swap_on_publication)

    with tool_runtime_context(_tool_context(tmp_path)):
        result = finalize_tool_media(image_result(image_bytes(), metadata={}))

    receipt = json.loads(result.content)
    assert result.images
    assert "attachment_warning" in receipt
    assert "attachment_id" not in receipt
    assert list(outside.iterdir()) == []
    assert list(original_media.iterdir()) == []
    assert not list((tmp_path / "attachments").glob("*.json"))


def test_retention_cleans_image_after_metadata_write_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Failed registration removes both the unpublished metadata and retained image."""
    original_replace = os.replace

    def fail_metadata_publication(
        source: str | Path,
        destination: str | Path,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        if str(destination).endswith(".json"):
            message = "Metadata write failed"
            raise OSError(message)
        original_replace(source, destination, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    monkeypatch.setattr(os, "replace", fail_metadata_publication)

    with tool_runtime_context(_tool_context(tmp_path)):
        result = finalize_tool_media(image_result(image_bytes(), metadata={}))

    receipt = json.loads(result.content)
    assert result.images
    assert "attachment_warning" in receipt
    assert "attachment_id" not in receipt
    assert list((tmp_path / "incoming_media").iterdir()) == []
    assert list((tmp_path / "attachments").iterdir()) == []


def test_retention_does_not_traverse_replaced_directory_after_descriptor_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finishing retention cannot run path-based cleanup through a newly swapped directory."""
    media = tmp_path / "incoming_media"
    media.mkdir()
    original_media = tmp_path / "original-media"
    outside = tmp_path / "outside"
    outside.mkdir()
    existing = outside / "existing.png"
    existing.write_bytes(b"unrelated existing image")
    os.utime(existing, (1, 1))
    original_close = os.close
    swapped = False

    def swap_after_close(descriptor: int) -> None:
        nonlocal swapped
        original_close(descriptor)
        if not swapped and list((tmp_path / "attachments").glob("*.json")):
            swapped = True
            media.rename(original_media)
            media.symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(os, "close", swap_after_close)

    with tool_runtime_context(_tool_context(tmp_path)):
        result = finalize_tool_media(image_result(image_bytes(), metadata={}))

    assert swapped
    assert result.images
    assert existing.read_bytes() == b"unrelated existing image"


def test_a_viewed_image_stays_ready_when_the_active_model_takes_no_images(tmp_path: Path) -> None:
    """The request pipeline marks the view unsupported for a route that never sends images; retention keeps it ready."""
    context = _tool_context(tmp_path)
    config = context.current_config.model_copy(
        update={"models": {"default": ModelConfig(provider="cerebras", id="test-model")}},
    )
    context = dataclasses.replace(context, config=config, active_model_name="default")
    result = image_result(image_bytes(), metadata={})

    with tool_runtime_context(context):
        finalized = finalize_tool_media(result)

    receipt = json.loads(finalized.content)
    assert "attachment_id" in receipt
    assert receipt["view_status"] == "ready"
    assert finalized.images == result.images


@pytest.mark.parametrize("case", ["no_storage", "two_images"])
def test_a_view_without_storage_or_with_more_than_one_image_is_returned_as_it_is(tmp_path: Path, case: str) -> None:
    """Only one image a turn with storage delivered is retained; anything else reaches the model unchanged."""
    context = _tool_context(tmp_path)
    result = image_result(image_bytes(), metadata={})
    if case == "no_storage":
        context = dataclasses.replace(context, storage_path=None)
    else:
        result = dataclasses.replace(result, images=result.images * 2)

    with tool_runtime_context(context):
        finalized = finalize_tool_media(result)

    assert finalized == result
    assert not list(tmp_path.glob("attachments/*.json"))


def test_inline_video_does_not_reuse_a_handle_with_replaced_bytes(tmp_path: Path) -> None:
    """Matching metadata is not proof that a retained handle still resolves to the viewed bytes."""
    context = _tool_context(tmp_path, attachment_ids=("att_clip",))
    original = tmp_path / "clip.mp4"
    original.write_bytes(b"original")
    record = register_local_attachment(
        tmp_path,
        original,
        kind="video",
        attachment_id="att_clip",
        room_id=context.room_id,
        thread_id=context.resolved_thread_id,
    )
    assert record is not None
    video = Video(id=record.attachment_id, content=b"original")
    assert reusable_inline_video_attachment(context, video) == record.attachment_id

    replacement = tmp_path / "replacement.mp4"
    replacement.write_bytes(b"replaced")
    replacement.replace(record.local_path)

    assert reusable_inline_video_attachment(context, video) is None
