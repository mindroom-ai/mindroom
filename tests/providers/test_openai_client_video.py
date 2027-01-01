"""Admission and byte budgets for the OpenAI client video exchange."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

import pytest

from mindroom.attachments import video as video_reader
from mindroom.llm.media import Video
from mindroom.llm.messages import Message
from mindroom.providers.openai import client_video
from mindroom.providers.openai.client_video import VideoExchangeBudget, video_sources

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("size", [64, 65])
def test_video_source_admission_bounds_bytes_and_stamped_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    size: int,
) -> None:
    """Retained paths and immutable bytes share the same admission boundary."""
    monkeypatch.setattr(client_video, "RETAINED_MEDIA_MAX_BYTES", 64)
    monkeypatch.setattr(video_reader, "RETAINED_MEDIA_MAX_BYTES", 64)
    payload = b"v" * size
    path = tmp_path / "retained.mp4"
    path.write_bytes(payload)
    admitted = video_sources([Message(role="user", videos=[Video(filepath=str(path)), Video(content=payload)])])
    assert [source.read() for source in admitted.values()] == ([payload, payload] if size == 64 else [])


@pytest.mark.parametrize("kind", ["image", "audio"])
@pytest.mark.parametrize("over", [False, True])
def test_video_inline_part_boundary(monkeypatch: pytest.MonkeyPatch, kind: str, over: bool) -> None:
    """The image limit applies before base64 encoding; the audio limit includes the complete data URL."""
    raw = b"sample" * 8 + b"!"  # Padding matters at the exact decoded image boundary.
    url = f"data:{kind}/{'jpeg' if kind == 'image' else 'wav'};base64,{base64.b64encode(raw).decode('ascii')}"
    monkeypatch.setattr(client_video, "_MAX_INLINE_PART_BYTES", (len(raw) if kind == "image" else len(url)) - over)
    assert VideoExchangeBudget().accept({"type": f"input_{kind}", f"{kind}_url": url}) is not over


@pytest.mark.parametrize("over", [False, True])
def test_video_exchange_byte_boundary(monkeypatch: pytest.MonkeyPatch, over: bool) -> None:
    """Ordinary inline file bytes also take space in a private exchange's request body."""
    prefix = {"type": "input_file", "file_data": "data:application/pdf;base64,AAAA"}
    budget = VideoExchangeBudget()
    assert budget.accept(prefix)
    assert budget.used_bytes >= len(prefix["file_data"])
    monkeypatch.setattr(client_video, "_MAX_EXCHANGE_BYTES", budget.used_bytes)
    if over:
        prefix["file_data"] += "A"
    assert VideoExchangeBudget().accept(prefix) is not over
