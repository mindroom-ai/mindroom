"""Bounded, message-free replay frames for turn-less compaction of the exact conversation store and scope."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.llm.provider import ModelRequest

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.history.types import HistoryScope
    from mindroom.llm.messages import Message


type WarmFrameKey = tuple[Path | str, str, str]

_MAX_WARM_FRAMES = 256
_DEFAULT_ON_SEND = ModelRequest(messages=()).on_send

_WARM_FRAMES_LOCK = threading.Lock()
_WARM_FRAMES: OrderedDict[WarmFrameKey, tuple[ModelRequest, tuple[Message, ...]]] = OrderedDict()


def warm_frame_key(storage_identity: Path | str, scope: HistoryScope, session_id: str) -> WarmFrameKey:
    """Return the warm-frame lookup key for one scope session."""
    return (storage_identity, scope.key, session_id)


def remember_fork_frame(
    key: WarmFrameKey,
    request: ModelRequest,
    system_messages: Sequence[Message] | None = None,
) -> None:
    """Store a message-free request template and leading system messages for manual and idle compaction.

    When ``system_messages`` is omitted, extracts leading ``role == "system"`` messages from ``request.messages``.
    """
    if request.tool_choice is not None:
        return  # A tool-disabled frame cannot be forked and must not replace an eligible frame.
    if system_messages is None:
        leading = next((i for i, msg in enumerate(request.messages) if msg.role != "system"), len(request.messages))
        system = tuple(request.messages[:leading])
    else:
        system = tuple(system_messages)
    clean = replace(
        request,
        messages=(),
        retry_budget=None,
        on_send=_DEFAULT_ON_SEND,
        prompt_hold_pin=None,
        provider_call_sink=None,
        refused_routes=None,
        _request_digest_memo=None,
        rejected_inline_files=None,
    )
    with _WARM_FRAMES_LOCK:
        _WARM_FRAMES[key] = (clean, tuple(message for message in system if not message.ephemeral))
        _WARM_FRAMES.move_to_end(key)
        while len(_WARM_FRAMES) > _MAX_WARM_FRAMES:
            _WARM_FRAMES.popitem(last=False)


def has_fork_frame(key: WarmFrameKey) -> bool:
    """Check whether a frame exists without refreshing its eviction order."""
    with _WARM_FRAMES_LOCK:
        return key in _WARM_FRAMES


def lookup_fork_frame(key: WarmFrameKey) -> tuple[ModelRequest, tuple[Message, ...]] | None:
    """Return ``(template, system_messages)`` for ``key`` when present."""
    with _WARM_FRAMES_LOCK:
        entry = _WARM_FRAMES.get(key)
        if entry is None:
            return None
        _WARM_FRAMES.move_to_end(key)
        return entry


def _clear_fork_frames() -> None:
    """Drop all remembered fork frames."""
    with _WARM_FRAMES_LOCK:
        _WARM_FRAMES.clear()


__all__ = ["WarmFrameKey", "has_fork_frame", "lookup_fork_frame", "remember_fork_frame", "warm_frame_key"]
