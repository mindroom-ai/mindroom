"""One-shot live input for a single model step; no media on messages, run records or tool contexts."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from mindroom.llm.media import Image

__all__ = ["LiveVision", "live_image_seen", "live_tool_scope"]


class LiveVision:
    """Bind a lazy consent check to the turn, not pixels to a serializable request or a reusable agent."""

    def __init__(self, turn_id: str, current: Callable[[], Image | None]) -> None:
        self.turn_id = turn_id
        self.received = False
        self._current: Callable[[], Image | None] | None = current

    def claim(self) -> Callable[[], Image | None] | None:
        """Reserve the check before admission or I/O; even a failed attempt consumes it."""
        current, self._current = self._current, None
        return current


@dataclass(slots=True)
class _Receipt:
    turn_id: str | None


_RECEIPT: ContextVar[_Receipt | None] = ContextVar("live_image_receipt", default=None)


def live_image_seen(turn_id: str | None) -> bool:
    """Whether this tool batch's completed response received an image. Not a grant or freshness check."""
    receipt = _RECEIPT.get()
    return bool(turn_id and receipt and receipt.turn_id == turn_id)


@contextmanager
def live_tool_scope(vision: LiveVision | None, *, received: bool) -> Iterator[None]:
    """Expose only the matching response's receipt; expire even copies held by a spawned task."""
    receipt = _Receipt(vision.turn_id) if received and vision else None
    if receipt is None and _RECEIPT.get() is None:
        yield
        return
    token = _RECEIPT.set(receipt)
    try:
        yield
    finally:
        if receipt is not None:
            receipt.turn_id = None
        _RECEIPT.reset(token)
