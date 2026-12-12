"""Own the primary's bounded, best-effort recording path and drain it on shutdown."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.logging_config import get_logger
from mindroom.requester_identity import resolve_human_requester_alias

from .classify import action_id, agent_scope, category_for
from .models import ActivityRecord, AgentActionDetail, now_ms
from .redaction import arguments_preview, metadata_preview, preview, text
from .store import ActivityStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

    from .classify import SourceKind
    from .models import ActionStatus

__all__ = [
    "ActivityContext",
    "AgentActivityRecorder",
    "activity_enabled",
    "current_tool_activity_key",
    "record_activity",
]

logger = get_logger(__name__)
_ACTIVE: dict[Path, AgentActivityRecorder] = {}
_BATCH_SIZE = 128
_PRUNE_INTERVAL_SECONDS = 300
# Specialized execution boundaries can project the same invocation with better event attribution.
current_tool_activity_key: ContextVar[tuple[str, ...] | None] = ContextVar("agent_activity_tool_key", default=None)


class AgentActivityRecorder:
    """A single async consumer, with all SQLite work offloaded and no producer waits."""

    def __init__(self, storage_root: Path, *, max_pending: int = 4096) -> None:
        self.storage_root = storage_root
        self.store = ActivityStore(storage_root / "tracking" / "agent_activity.sqlite")
        self._queue: asyncio.Queue[ActivityRecord | None] = asyncio.Queue(maxsize=max_pending)
        self._task: asyncio.Task[None] | None = None
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent_activity")
        self._next_warning = 0.0
        self.dropped = 0

    async def start(self) -> None:
        """Bind this primary after it has claimed the runtime's journal."""
        try:
            await asyncio.get_running_loop().run_in_executor(self._writer, self.store.initialize)
        except BaseException:
            self._writer.shutdown(wait=False)
            raise
        self._task = asyncio.create_task(self._run(), name="agent_activity_writer")
        _ACTIVE[self.storage_root] = self

    async def stop(self) -> None:
        """Unbind producers and flush accepted rows before releasing the primary's journal."""
        task = self._task
        if task is not None:
            if _ACTIVE.get(self.storage_root) is self:
                del _ACTIVE[self.storage_root]
            await self._queue.put(None)
            await task
            self._task = None
            self._writer.shutdown(wait=False)

    def _drop(self, count: int) -> None:
        self.dropped += count
        if (now := time.monotonic()) >= self._next_warning:
            self._next_warning = now + 60
            logger.warning("agent_activity_records_dropped", total=self.dropped)

    def _accepts(self) -> bool:
        """Avoid even preview work when the queue is saturated."""
        if self._queue.full():
            self._drop(1)
            return False
        return True

    def enqueue(self, record: ActivityRecord) -> None:
        """Enqueue a bounded, sanitized record from the primary loop without waiting."""
        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            self._drop(1)

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            try:
                record = await asyncio.wait_for(self._queue.get(), timeout=_PRUNE_INTERVAL_SECONDS)
            except TimeoutError:
                try:
                    await loop.run_in_executor(self._writer, self.store.prune)
                except Exception:
                    logger.warning("agent_activity_prune_failed")
                continue
            batch = []
            while record is not None:
                batch.append(record)
                if len(batch) == _BATCH_SIZE or self._queue.empty():
                    break
                record = self._queue.get_nowait()
            if batch:
                try:
                    await loop.run_in_executor(self._writer, self.store.write, batch)
                except Exception:
                    self._drop(len(batch))
                    logger.debug("agent_activity_write_failed", exc_info=True)
            if record is None:
                return


@dataclass(frozen=True, slots=True)
class ActivityContext:
    """Attribution captured by the primary, not taken from a tool's arguments or output."""

    agent_name: str
    requester_id: str | None
    room_id: str | None
    thread_id: str | None = None
    event_id: str | None = None
    related_agents: tuple[str, ...] = ()


def activity_enabled(runtime_paths: RuntimePaths) -> bool:
    """Whether this process owns activity recording for the given runtime."""
    return runtime_paths.storage_root in _ACTIVE


def record_activity(
    config: Config,
    runtime_paths: RuntimePaths,
    context: ActivityContext,
    source: SourceKind,
    key: tuple[str, ...],
    status: ActionStatus,
    summary: str,
    *,
    tool_name: str | None = None,
    tool_action: str | None = None,
    arguments: dict[str, Any] | None = None,
    render_arguments: Callable[[dict[str, object]], str] | None = None,
    result: object = None,
    error: object = None,
    duration_ms: int | None = None,
    timestamp_ms: int | None = None,
    raw_status: str | None = None,
) -> None:
    """Sanitize bounded metadata and hand it to this storage root's primary writer, if running."""
    recorder = _ACTIVE.get(runtime_paths.storage_root)
    if recorder is None or not context.room_id or not recorder._accepts():
        return
    # A stale boundary must not turn an unknown or deleted entity into a shared agent.
    if (
        context.agent_name != ROUTER_AGENT_NAME
        and context.agent_name not in config.agents
        and context.agent_name not in config.teams
    ):
        return
    related = tuple(name for name in context.related_agents if name != ROUTER_AGENT_NAME)
    if any(name not in config.agents and name not in config.teams for name in related):
        return
    try:
        now = now_ms()
        timestamp_ms = now if timestamp_ms is None else timestamp_ms
        scope, personal = agent_scope(config, context.agent_name, *related)
        requester = (
            resolve_human_requester_alias(context.requester_id, config, runtime_paths) if context.requester_id else None
        )
        # Identifiers must remain exact for ACLs and redaction probes; never truncate them into a different scope.
        if any(
            len(value) > 1024
            for value in (
                context.agent_name,
                context.room_id,
                context.thread_id or "",
                context.event_id or "",
                requester or "",
            )
        ):
            return
        detail = AgentActionDetail(
            action_id=action_id(source, *key),
            timestamp=ActivityRecord.timestamp_at(timestamp_ms),
            agent_name=context.agent_name,
            room_id=context.room_id,
            thread_id=context.thread_id,
            event_id=context.event_id,
            requester_user_id=requester,
            category=category_for(source, tool_name, tool_action),
            tool_name=text(tool_name, 128) if tool_name else None,
            status=status,
            summary=text(summary, 240),
            redacted_args_preview=(
                arguments_preview(arguments, render_arguments) if arguments and render_arguments is not None else None
            ),
            redacted_result_preview=preview(result),
            redacted_error_preview=preview(error),
            duration_ms=duration_ms,
            source_kind=source,
            metadata=metadata_preview(raw_status),
        )
        recorder.enqueue(ActivityRecord(detail, timestamp_ms, now, scope, personal))
    except Exception:
        # Audit must not change the outcome of an already executed action. Never log input values here.
        recorder._drop(1)
