"""In-memory reply records for driving streaming creates and progress directly in tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.reply_presentation import ProgressPermission

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import nio

    from mindroom.matrix.client_delivery import DeliveredMatrixEvent
    from mindroom.streaming import InitialSend, ProgressDelivered, ProgressState, ProgressWriteAhead

type SendTransport = Callable[[nio.AsyncClient, str, dict[str, Any]], Awaitable[DeliveredMatrixEvent | None]]


_SEND: SendTransport = partial(send_message_result, provenance=SYSTEM_OUTPUT)


class ProgressHooks(TypedDict):
    """The hooks a progress-only stream writes its progress edits through."""

    progress_write_ahead: ProgressWriteAhead
    progress_delivered: ProgressDelivered


class ReplyStreamHooks(ProgressHooks):
    """The hooks of a stream that owns its reply's create."""

    initial_send: InitialSend


@dataclass(frozen=True)
class ReplyWrite:
    """One write the streamer asked the reply's records for.

    ``progress`` asks to send a progress edit and ``progress_delivered``
    reports one that landed on ``event_id``; ``shown_live`` records what live
    frames showed, sending nothing.
    """

    kind: Literal["create", "progress", "progress_delivered", "shown_live"]
    progress: ProgressState
    content: dict[str, Any] | None = None
    display_text: str | None = None
    event_id: str | None = None


@dataclass
class FakeReplyRecords:
    """Record each progress write in memory and deliver creates through a transport."""

    send: SendTransport = _SEND
    # Answers to successive progress write-aheads; once used up, every edit may be sent.
    progress_permissions: list[ProgressPermission] = field(default_factory=list)
    writes: list[ReplyWrite] = field(default_factory=list)

    async def initial_send(
        self,
        client: nio.AsyncClient,
        room_id: str,
        content: dict[str, Any],
        display_text: str,
        *,
        progress: ProgressState,
    ) -> DeliveredMatrixEvent | None:
        """Record the reply's create, then send it."""
        self.writes.append(ReplyWrite("create", progress, dict(content), display_text))
        return await self.send(client, room_id, content)

    async def progress_write_ahead(self, progress: ProgressState, *, shown_live: bool = False) -> ProgressPermission:
        """Record one progress edit and answer it from the scripted permissions."""
        self.writes.append(ReplyWrite("shown_live" if shown_live else "progress", progress))
        return self.progress_permissions.pop(0) if self.progress_permissions else ProgressPermission.SEND

    def progress_delivered(self, progress: ProgressState, event_id: str) -> None:
        """Record the progress edit that landed."""
        self.writes.append(ReplyWrite("progress_delivered", progress, event_id=event_id))

    def progress_hooks(self) -> ProgressHooks:
        """Return the hooks for a progress-only stream."""
        return {"progress_write_ahead": self.progress_write_ahead, "progress_delivered": self.progress_delivered}

    def hooks(self) -> ReplyStreamHooks:
        """Return the hooks for a stream that owns its reply's create."""
        return {
            "progress_write_ahead": self.progress_write_ahead,
            "progress_delivered": self.progress_delivered,
            "initial_send": self.initial_send,
        }


def reply_hooks() -> ReplyStreamHooks:
    """Return the hooks of fresh reply records whose writes no test inspects."""
    return FakeReplyRecords().hooks()
