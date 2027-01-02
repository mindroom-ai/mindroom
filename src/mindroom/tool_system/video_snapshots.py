"""Bound the original video bytes retained by ordinary views in one model loop."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from typing import BinaryIO

    from mindroom.llm.messages import Message

__all__ = ["VideoSnapshotBudget", "VideoSnapshotError", "read_video_snapshot", "reserve_video_snapshot"]

# Leave room for the run's base64 and JSON copies during checkpoint and terminal saves.
_MAX_VIDEO_SNAPSHOT_BYTES = 128 * 1024 * 1024
_ACTIVE_BUDGET: ContextVar[VideoSnapshotBudget | None] = ContextVar("video_snapshot_budget", default=None)


class VideoSnapshotError(ValueError):
    """The view could not retain a bounded snapshot."""


class VideoSnapshotBudget:
    """Share byte reservations across the run's batches and their I/O threads."""

    def __init__(self, messages: Sequence[Message]) -> None:
        """Count current run inputs, including the snapshots carried into an approval resume."""
        self._used = sum(
            len(video.content)
            for message in messages
            if not message.from_history
            for video in message.videos or ()
            if isinstance(video.content, bytes)
        )
        self._lock = Lock()

    @contextmanager
    def bind(self) -> Iterator[None]:
        """Expose the shared budget only while dispatching this run's ordinary tools."""
        token = _ACTIVE_BUDGET.set(self)
        try:
            yield
        finally:
            _ACTIVE_BUDGET.reset(token)

    @contextmanager
    def reserve(self, size: int) -> Iterator[None]:
        """Hold capacity through an in-flight read, refunding a failed read."""
        with self._lock:
            if size > _MAX_VIDEO_SNAPSHOT_BYTES - self._used:
                msg = "This run's video snapshot limit would be exceeded. Try a smaller clip or view it in a new turn."
                raise VideoSnapshotError(msg)
            self._used += size
        try:
            yield
        except BaseException:
            with self._lock:
                self._used -= size
            raise


@contextmanager
def reserve_video_snapshot(size: int) -> Iterator[None]:
    """Reserve before reading; charge successful snapshots until the run ends."""
    budget = _ACTIVE_BUDGET.get()
    if budget is None:
        yield
    else:
        with budget.reserve(size):
            yield


def read_video_snapshot(file: BinaryIO, size: int) -> bytes:
    """Read at most the size checked on the authorized descriptor, plus one byte to detect growth."""
    with reserve_video_snapshot(size):
        payload = file.read(size + 1)
        if len(payload) != size:
            msg = "Video size changed during the view. Try again once the file is stable."
            raise VideoSnapshotError(msg)
        return payload
