"""Bounded, process-local ownership of manual replay frames and completed-answer refresh allowances."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple
from weakref import ReferenceType, ref

from mindroom.llm.messages import is_queued_notice_message
from mindroom.llm.prompt_cache import prompt_activity_window
from mindroom.llm.provider import ModelRequest
from mindroom.llm.request_identity import is_v2_stamp
from mindroom.llm.runs import RunStatus

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.history.types import HistoryScope
    from mindroom.hooks.registry import HookRegistryLifetime
    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import SessionWarmKey
    from mindroom.llm.provider import CacheCredentialVersion
    from mindroom.llm.runs import AnyRunRecord

__all__ = [
    "WarmCacheLease",
    "WarmFrameKey",
    "complete_warm_answer",
    "has_fork_frame",
    "invalidate_warm_leases",
    "lookup_fork_frame",
    "lookup_warm_lease",
    "remember_answer_frame",
    "remember_fork_frame",
    "session_warm_touch",
    "warm_activity_window",
    "warm_frame_key",
]

type WarmFrameKey = tuple[Path | str, str, str]

_MAX_WARM_FRAMES = 256
_DEFAULT_ON_SEND = ModelRequest(messages=()).on_send

_WARM_FRAMES_LOCK = threading.Lock()
_WARM_FRAMES: OrderedDict[WarmFrameKey, _WarmFrame] = OrderedDict()


@dataclass(slots=True, eq=False)
class WarmCacheLease:
    """Evidence and spend for one answer; an evicted or replaced owner cannot be reinstated."""

    key: WarmFrameKey
    run_id: str
    answer_id: str
    request_identity: str
    routing: str
    owner: ReferenceType[HookRegistryLifetime]
    credential_version: CacheCredentialVersion
    completed: bool = False
    payer: str | None = None
    stopped: bool = False
    attempts: int = 0
    spent: float = 0.0
    touch: tuple[float, float] | None = None
    session_hint: SessionWarmKey | None = None

    def matches(self, answer: Message) -> bool:
        """Bind evidence to this answer, not merely another message with the same prefix."""
        return (answer.id, answer.meta.request_identity, answer.meta.cache_routing) == (
            self.answer_id,
            self.request_identity,
            self.routing,
        )

    def _owner_active(self) -> bool:
        """Refuse work from a retired bot without keeping its runtime alive."""
        owner = self.owner()
        return owner is not None and owner.is_active()

    def is_current(self) -> bool:
        """Check that this owner still belongs to its bounded frame."""
        with _WARM_FRAMES_LOCK:
            frame = _WARM_FRAMES.get(self.key)
            return frame is not None and frame.lease is self and self._owner_active()


class _WarmFrame(NamedTuple):
    template: ModelRequest
    system: tuple[Message, ...]
    lease: WarmCacheLease | None


def warm_frame_key(storage_identity: Path | str, scope: HistoryScope, session_id: str) -> WarmFrameKey:
    """Return the warm-frame lookup key for one scope session."""
    return (storage_identity, scope.key, session_id)


def remember_fork_frame(
    key: WarmFrameKey,
    request: ModelRequest,
    system_messages: Sequence[Message] | None = None,
    *,
    lease: WarmCacheLease | None = None,
) -> None:
    """Store a message-free request template and leading system messages for live ``/compact``.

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
    )
    with _WARM_FRAMES_LOCK:
        _WARM_FRAMES[key] = _WarmFrame(clean, tuple(message for message in system if not message.ephemeral), lease)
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
        return entry.template, entry.system


def remember_answer_frame(
    key: WarmFrameKey,
    run_id: str,
    request: ModelRequest,
    answer: Message,
    owner: HookRegistryLifetime,
    credential_version: CacheCredentialVersion,
) -> None:
    """Capture the actual accepted request, without granting spend before the completed row is written."""
    stamp, route = answer.meta.request_identity, answer.meta.cache_routing
    if (
        not owner.is_active()
        or request.tool_choice is not None
        or request.output_schema is not None
        or request.has_ephemeral_messages
        or not request.overrides.prompt_cache
        or request.strip_encrypted_replay
        or answer.tool_calls
        or any(is_queued_notice_message(message) for message in request.messages)
        or answer.meta.aggregate_usage
        or answer.meta.attempt_rewritten
        or answer.meta.fallback_model is not None
        or stamp is None
        or route is None
        or not (is_v2_stamp(stamp) and is_v2_stamp(route))
    ):
        return
    lease = WarmCacheLease(key, run_id, answer.id, stamp, route, ref(owner), credential_version)
    remember_fork_frame(key, request, lease=lease)


def complete_warm_answer(key: WarmFrameKey, record: AnyRunRecord) -> None:
    """Promote only this process's pending answer after the owning run was successfully stored."""
    if record.status is not RunStatus.completed or record.parent_run_id is not None or not record.messages:
        return
    answer = record.messages[-1]
    with _WARM_FRAMES_LOCK:
        frame = _WARM_FRAMES.get(key)
        if (
            frame is not None
            and (lease := frame.lease) is not None
            and lease.run_id == record.run_id
            and lease.matches(answer)
            and lease._owner_active()
        ):
            lease.completed = True
            lease.payer = record.user_id
        elif frame is not None and frame.lease is not None and frame.lease.completed:
            _WARM_FRAMES[key] = frame._replace(lease=None)


def lookup_warm_lease(key: WarmFrameKey, answer: Message) -> WarmCacheLease | None:
    """Return completed evidence only for the exact current answer of this store and scope."""
    with _WARM_FRAMES_LOCK:
        frame = _WARM_FRAMES.get(key)
        if (
            frame is not None
            and (lease := frame.lease) is not None
            and lease.completed
            and lease.matches(answer)
            and lease._owner_active()
        ):
            return lease
    return None


def warm_activity_window(
    key: WarmFrameKey | None,
    answer: Message,
    *,
    credential_version: CacheCredentialVersion | None,
) -> tuple[float, float] | None:
    """Use a refresh only in the same store, for an answer whose prefix the caller has verified."""
    lease = lookup_warm_lease(key, answer) if key is not None else None
    if lease is not None and lease.credential_version == credential_version and lease.touch is not None:
        return lease.touch
    return prompt_activity_window(answer)


def session_warm_touch(key: SessionWarmKey) -> float | None:
    """Project a routing hint from the bounded frames without opening the conversation store."""
    with _WARM_FRAMES_LOCK:
        return next(
            (
                lease.touch[1]
                for frame in reversed(_WARM_FRAMES.values())
                if (lease := frame.lease) is not None
                and lease.touch is not None
                and lease.session_hint == key
                and lease.credential_version == key[-1]
                and lease._owner_active()
            ),
            None,
        )


def invalidate_warm_leases() -> None:
    """Forget paid replay opportunities, without removing manual compaction frames."""
    with _WARM_FRAMES_LOCK:
        for key, frame in _WARM_FRAMES.items():
            if frame.lease is not None:
                _WARM_FRAMES[key] = frame._replace(lease=None)


def _clear_fork_frames() -> None:
    """Drop all remembered fork frames."""
    with _WARM_FRAMES_LOCK:
        _WARM_FRAMES.clear()
