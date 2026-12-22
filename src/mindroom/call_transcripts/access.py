"""Room access evidence and refusal types shared by call admission and delivery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = [
    "NOT_IN_ROOM",
    "NO_SUCH_CALL",
    "TOO_LATE",
    "UNREADABLE",
    "CallRefusedError",
    "ExternalRoom",
    "RefusalCode",
    "require_poster",
]

NO_SUCH_CALL = "This call does not exist."
NOT_IN_ROOM = "You are not in this room."
TOO_LATE = "It is too late to add to this call's transcript."
UNREADABLE = "The room cannot be checked right now."

type RefusalCode = Literal[
    "forbidden",
    "not-found",
    "invalid",
    "paused",
    "call-in-progress",
    "too-many-requests",
    "unavailable",
    "too-large",
    "unsupported-audio",
]


class CallRefusedError(Exception):
    """A request the call's rules refuse: ``code`` and the sentence say why, ``retry_after`` when to try again."""

    def __init__(self, *, code: RefusalCode, message: str, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.code: RefusalCode = code
        self.message = message
        self.retry_after = retry_after
        """Whole seconds to wait before trying again, for ``too-many-requests``."""


@dataclass(frozen=True, slots=True)
class ExternalRoom:
    """A fresh room snapshot for external recording, before any private audience proof."""

    joined: bool
    may_post: bool | None = None
    poster_may_post: bool | None = None
    encrypted: bool = False
    personal: bool = False
    viewer_joined: bool = False


def require_poster(may_post: bool | None, *, message: str = "You may not post messages in this room.") -> None:
    """Refuse when posting power is unreadable or denied."""
    if may_post is None:
        raise CallRefusedError(code="unavailable", message=UNREADABLE)
    if not may_post:
        raise CallRefusedError(code="forbidden", message=message)
