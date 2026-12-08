"""Backend-independent notifications of committed conversation activity and newly verifiable stores."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from types import MethodType
from typing import TYPE_CHECKING
from weakref import ReferenceType, WeakMethod, ref

from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.history.types import HistoryScope

__all__ = [
    "PrivateOwnerBackfill",
    "SessionActivity",
    "SessionActivityScope",
    "notify_session_activity",
    "subscribe_session_activity",
]

logger = get_logger(__name__)


@dataclass(frozen=True)
class SessionActivityScope:
    """The logical conversation store for an owner in a runtime, possibly scoped to one requester."""

    storage_root: Path
    owner: HistoryScope
    requester_id: str | None


@dataclass(frozen=True)
class SessionActivity:
    """A committed write to one conversation."""

    scope: SessionActivityScope
    session_id: str


@dataclass(frozen=True)
class PrivateOwnerBackfill:
    """A recovered primary owner record can expose existing stores, potentially for several agents."""

    storage_root: Path


type _Listener = Callable[[SessionActivity | PrivateOwnerBackfill], None]
_listeners: dict[object, ReferenceType[_Listener]] = {}
_lock = Lock()


def subscribe_session_activity(callback: _Listener) -> Callable[[], None]:
    """Listen on the writing thread while the callback (or its bound instance) lives; return a way to unsubscribe."""
    token = object()

    def unsubscribe(_dead: ReferenceType[_Listener] | None = None) -> None:
        with _lock:
            _listeners.pop(token, None)

    with _lock:
        _listeners[token] = (
            WeakMethod(callback, unsubscribe) if isinstance(callback, MethodType) else ref(callback, unsubscribe)
        )
    return unsubscribe


def notify_session_activity(event: SessionActivity | PrivateOwnerBackfill) -> None:
    """Publish a durable change without holding the subscriber lock or failing the writer."""
    with _lock:
        listeners = tuple(_listeners.values())
    for listener in listeners:
        if (callback := listener()) is not None:
            try:
                callback(event)
            except Exception:
                logger.exception("Session activity listener failed")
