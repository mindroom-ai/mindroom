"""Own the primary's bounded, best-effort recording path and drain it on shutdown."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.logging_config import get_logger
from mindroom.requester_identity import resolve_human_requester_alias

from . import classify
from .classify import action_id, agent_scope, category_for
from .models import ActivityRecord, ActivitySettlement, AgentActionDetail, now_ms
from .redaction import metadata_preview, text
from .store import ActivityStore

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from pathlib import Path
    from typing import Literal

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

    from .classify import SourceKind
    from .models import ActionStatus

__all__ = [
    "ActivityContext",
    "AgentActivityRecorder",
    "activity_enabled",
    "current_tool_activity_key",
    "expire_automation_activity",
    "is_configured_activity_agent",
    "native_tool_reported_error",
    "reconcile_delivered_automation_activity",
    "record_activity",
    "settle_activity",
    "settle_recovered_automation_activity",
    "tool_activity_scope",
]

logger = get_logger(__name__)
_ACTIVE: dict[Path, AgentActivityRecorder] = {}
_BATCH_SIZE = 128
_PRUNE_INTERVAL_SECONDS = 300


@dataclass(frozen=True, slots=True)
class _AutomationExpiry:
    updated_at_ms: int
    cutoff_ms: int


type _Write = ActivityRecord | ActivitySettlement | _AutomationExpiry


@dataclass(slots=True)
class _ToolActivityScope:
    key: tuple[str, ...] | None


_TOOL_ACTIVITY_SCOPE: ContextVar[_ToolActivityScope | None] = ContextVar("agent_activity_tool_scope", default=None)


def current_tool_activity_key() -> tuple[str, ...] | None:
    """Let specialized writes attribute an event to the tool invocation that is still running."""
    scope = _TOOL_ACTIVITY_SCOPE.get()
    return None if scope is None else scope.key


@contextmanager
def tool_activity_scope(key: tuple[str, ...] | None) -> Iterator[None]:
    """Expose the invocation key only until this tool call exits, even in copied contexts."""
    scope = _ToolActivityScope(key)
    token = _TOOL_ACTIVITY_SCOPE.set(scope)
    try:
        yield
    finally:
        scope.key = None
        _TOOL_ACTIVITY_SCOPE.reset(token)


class AgentActivityRecorder:
    """A single async consumer, with all SQLite work offloaded and no producer waits."""

    def __init__(self, storage_root: Path, *, max_pending: int = 4096) -> None:
        self.storage_root = storage_root
        self.store = ActivityStore(storage_root / "tracking" / "agent_activity.sqlite")
        self._queue: asyncio.Queue[_Write | None] = asyncio.Queue(maxsize=max_pending)
        self._task: asyncio.Task[None] | None = None
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent_activity")
        self._recovered_automations: dict[str, tuple[str, str, bool]] = {}
        self._next_warning = 0.0
        self.dropped = 0

    async def start(self) -> None:
        """Bind this primary after it has claimed the runtime's journal."""
        try:
            initialize = asyncio.get_running_loop().run_in_executor(self._writer, self.store.initialize)
            self._recovered_automations = await wait_for_future_until_complete(initialize)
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
            sentinel = asyncio.create_task(self._queue.put(None))
            try:
                await asyncio.wait((task, sentinel), return_when=asyncio.FIRST_COMPLETED)
                await task
            finally:
                sentinel.cancel()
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

    def enqueue(self, record: _Write) -> None:
        """Enqueue a bounded, sanitized record from the primary loop without waiting."""
        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            self._drop(1)

    def _write_batch(self, batch: list[_Write]) -> None:
        records: list[ActivityRecord | ActivitySettlement] = []
        for item in batch:
            if isinstance(item, _AutomationExpiry):
                # Preserve queue order so the first terminal outcome wins.
                if records:
                    self.store.write(records)
                    records.clear()
                self.store.expire_running_automations(item.updated_at_ms, item.cutoff_ms)
            else:
                records.append(item)
        if records:
            self.store.write(records)

    async def _prune(self) -> None:
        try:
            # Retention can run between batches, but queued settlements must run before expiry.
            prune = partial(self.store.prune, expire_automations=self._queue.empty())
            await asyncio.get_running_loop().run_in_executor(self._writer, prune)
        except Exception:
            logger.warning("agent_activity_prune_failed")

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        last_prune, written = loop.time(), 0  # initialize() already pruned.
        while True:
            try:
                record = await asyncio.wait_for(self._queue.get(), timeout=_PRUNE_INTERVAL_SECONDS)
            except TimeoutError:
                await self._prune()
                last_prune, written = loop.time(), 0
                continue
            if record is None:
                return
            batch = [record]
            while len(batch) < _BATCH_SIZE and not self._queue.empty():
                record = self._queue.get_nowait()
                if record is None:
                    break
                batch.append(record)
            try:
                await loop.run_in_executor(self._writer, self._write_batch, batch)
            except Exception:
                self._drop(len(batch))
                logger.debug("agent_activity_write_failed", exc_info=True)
            else:
                written += len(batch)
            if written >= self.store.prune_batch or loop.time() - last_prune >= _PRUNE_INTERVAL_SECONDS:
                await self._prune()
                last_prune, written = loop.time(), 0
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


def native_tool_reported_error(
    tool: tuple[str | None, str],
    result: object,
    *,
    is_builtin: bool,
    registered_toolkit: str | None = None,
) -> bool:
    """Classify a tool's native result for the activity recorder."""
    return classify.native_tool_reported_error(
        tool,
        result,
        is_builtin=is_builtin,
        registered_toolkit=registered_toolkit,
    )


def is_configured_activity_agent(config: Config, name: str) -> bool:
    """Whether an action can be safely attributed to this entity in the current config."""
    return name == ROUTER_AGENT_NAME or name in config.agents or name in config.teams


def expire_automation_activity(runtime_paths: RuntimePaths, *, updated_at_ms: int, cutoff_ms: int) -> None:
    """Queue expiration in order with any prompt records and reply settlements."""
    recorder = _ACTIVE.get(runtime_paths.storage_root)
    if recorder is not None:
        recorder.enqueue(_AutomationExpiry(updated_at_ms, cutoff_ms))


def settle_recovered_automation_activity(
    runtime_paths: RuntimePaths,
    event_id: str,
    status: Literal["completed", "failed"],
    summary: str,
) -> None:
    """Settle a pre-restart automation, without enqueueing writes for ordinary replies."""
    recorder = _ACTIVE.get(runtime_paths.storage_root)
    if recorder is None:
        return
    recovered_id = action_id("automation", event_id)
    candidate = recorder._recovered_automations.get(recovered_id)
    if candidate is None:
        return
    _agent, _event_id, was_running = candidate
    if was_running:
        recorder._recovered_automations.pop(recovered_id)
        settle_activity(runtime_paths, "automation", (event_id,), status, summary)


async def reconcile_delivered_automation_activity(
    runtime_paths: RuntimePaths,
    agent_name: str,
    acknowledged_outcomes: Callable[[tuple[str, ...]], Awaitable[dict[str, bool]]],
) -> None:
    """Repair pre-restart audits from durable delivery facts without running automation steps."""
    recorder = _ACTIVE.get(runtime_paths.storage_root)
    if recorder is None:
        return
    candidates = {
        event_id: key for key, (agent, event_id, _) in recorder._recovered_automations.items() if agent == agent_name
    }
    if not candidates:
        return
    outcomes = await acknowledged_outcomes(tuple(candidates))
    settlements = {candidates[event_id]: succeeded for event_id, succeeded in outcomes.items()}
    if settlements:
        # Commit before forgetting the candidates; the bounded observation queue can drop writes.
        await asyncio.get_running_loop().run_in_executor(
            recorder._writer,
            recorder.store.settle_delivered_automations,
            now_ms(),
            settlements,
        )
        for key in settlements:
            recorder._recovered_automations.pop(key, None)


def settle_activity(
    runtime_paths: RuntimePaths,
    source: Literal["approval", "automation", "delegation"],
    key: tuple[str, ...],
    status: Literal["approved", "denied", "completed", "failed"],
    summary: str,
    *,
    raw_status: str | None = None,
    duration_ms: int | None = None,
) -> None:
    """Settle an existing running row without creating or re-attributing it."""
    recorder = _ACTIVE.get(runtime_paths.storage_root)
    if recorder is not None and recorder._accepts():
        recorder.enqueue(
            ActivitySettlement(
                action_id(source, *key),
                source,
                now_ms(),
                status,
                text(summary, 240),
                metadata_preview(raw_status),
                duration_ms,
            ),
        )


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
    canonical_tool_name: str | None = None,
    tool_action: str | None = None,
    error: str | None = None,
    duration_ms: int | None = None,
    timestamp_ms: int | None = None,
    raw_status: str | None = None,
) -> None:
    """Sanitize bounded metadata and hand it to this storage root's primary writer, if running."""
    recorder = _ACTIVE.get(runtime_paths.storage_root)
    if recorder is None or not context.room_id or not recorder._accepts():
        return
    # A stale boundary must not turn an unknown or deleted entity into a shared agent.
    names = (context.agent_name, *(name for name in context.related_agents if name != ROUTER_AGENT_NAME))
    if not all(is_configured_activity_agent(config, name) for name in names):
        if source == "delegation" and status in ("completed", "failed"):
            settle_activity(runtime_paths, source, key, status, summary, raw_status=raw_status)
        return
    try:
        now = now_ms()
        timestamp_ms = now if timestamp_ms is None else timestamp_ms
        scope, personal = agent_scope(config, *names)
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
            category=category_for(source, canonical_tool_name, tool_action),
            tool_name=text(tool_name, 128) if tool_name else None,
            status=status,
            summary=text(summary, 240),
            redacted_args_preview=None,
            redacted_result_preview=None,
            redacted_error_preview=None if error is None else text(error, 2048),
            duration_ms=duration_ms,
            source_kind=source,
            metadata=metadata_preview(raw_status),
        )
        recorder.enqueue(ActivityRecord(detail, timestamp_ms, now, scope, personal))
    except Exception:
        # Audit must not change the outcome of an already executed action. Never log input values here.
        recorder._drop(1)
