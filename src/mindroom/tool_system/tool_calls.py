"""Durable, sanitized logging for tool calls."""

from __future__ import annotations

import atexit
import contextvars
import json
import logging
import math
import os
import traceback
from collections import defaultdict
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from logging.handlers import QueueHandler, RotatingFileHandler
from pathlib import Path
from queue import SimpleQueue
from threading import Event, RLock, Thread
from typing import TYPE_CHECKING, Literal, TypedDict, cast, override
from weakref import ref

import structlog

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_data, redact_sensitive_text

if TYPE_CHECKING:
    from collections.abc import Callable
    from io import TextIOWrapper

    from mindroom.approval.tool_approval import BackgroundScriptToolOrigin
    from mindroom.constants import RuntimePaths

__all__ = [
    "ToolCallTiming",
    "aclose_tool_call_logs",
    "record_tool_failure",
    "record_tool_success",
    "sanitize_failure_text",
    "sanitize_failure_value",
]

logger = get_logger(__name__)
_stdlib_logger = logging.getLogger(__name__)

_TRUNCATED = "... [truncated]"
_MAX_STRING_LENGTH = 2048
_MAX_TRACEBACK_LENGTH = 4096
_MAX_COLLECTION_ITEMS = 25
_MAX_REDACTION_DEPTH = 6
_TOOL_CALL_LOG_MAX_BYTES = 10 * 1024 * 1024
_TOOL_CALL_LOG_BACKUPS = 5
_MAX_QUEUED_TOOL_CALL_RECORDS = 10_000

type _JsonValue = None | bool | int | float | str | list["_JsonValue"] | dict[str, "_JsonValue"]


class _ToolCallRecordDict(TypedDict, total=False):
    """JSON-serializable schema for one persisted tool-call record."""

    timestamp: str
    tool_name: str
    agent_name: str | None
    channel: str | None
    room_id: str | None
    thread_id: str | None
    reply_to_event_id: str | None
    requester_id: str | None
    session_id: str | None
    correlation_id: str
    duration_ms: float
    arguments: _JsonValue
    success: bool
    result: _JsonValue
    timing: _JsonValue
    error_type: str
    error_message: str
    traceback: str
    origin: str
    run_id: str
    call_id: str
    toolkit_name: str
    function_name: str


@dataclass(frozen=True, slots=True)
class ToolCallTiming:
    """When one tool call's result was ready, which is its duration, and the phases measured before it."""

    result_ready_ms: float
    before_hooks_ms: float | None = None
    tool_body_ms: float | None = None

    def as_dict(self) -> dict[str, float]:
        """Return JSON-safe timing fields, omitting phases that were not measured."""
        fields = {
            "before_hooks_ms": self.before_hooks_ms,
            "result_ready_ms": self.result_ready_ms,
            "tool_body_ms": self.tool_body_ms,
        }
        return {key: _sanitize_duration_ms(value) for key, value in fields.items() if value is not None}


@dataclass(frozen=True, slots=True)
class _ToolCallRecord:
    """One sanitized tool-call record ready for warning logs and JSONL persistence."""

    timestamp: str
    tool_name: str
    agent_name: str | None
    channel: str | None
    room_id: str | None
    thread_id: str | None
    reply_to_event_id: str | None
    requester_id: str | None
    session_id: str | None
    correlation_id: str
    arguments: _JsonValue
    success: bool
    timing: ToolCallTiming
    result: _JsonValue | None = None
    error_type: str | None = None
    error_message: str | None = None
    traceback: str | None = None
    origin: str | None = None
    run_id: str | None = None
    call_id: str | None = None
    toolkit_name: str | None = None
    function_name: str | None = None

    @property
    def duration_ms(self) -> float:
        """The call's duration, the time its result was ready, JSON-safe."""
        return _sanitize_duration_ms(self.timing.result_ready_ms)

    def as_dict(self) -> _ToolCallRecordDict:
        """Return the record in JSON-serializable dictionary form."""
        record: dict[str, _JsonValue | str | float | bool | None] = {
            "timestamp": self.timestamp,
            "tool_name": self.tool_name,
            "reply_to_event_id": self.reply_to_event_id,
            "correlation_id": self.correlation_id,
            "duration_ms": self.duration_ms,
            "arguments": self.arguments,
            "success": self.success,
        }
        context_fields: dict[str, str | None] = {
            "agent_name": self.agent_name,
            "channel": self.channel,
            "room_id": self.room_id,
            "thread_id": self.thread_id,
            "requester_id": self.requester_id,
            "session_id": self.session_id,
        }
        record.update({key: value for key, value in context_fields.items() if value is not None})
        record["timing"] = cast("_JsonValue", self.timing.as_dict())
        if self.success or self.result is not None:
            record["result"] = self.result
        optional_fields: tuple[tuple[str, str | None], ...] = (
            ("error_type", self.error_type),
            ("error_message", self.error_message),
            ("traceback", self.traceback),
            ("origin", self.origin),
            ("run_id", self.run_id),
            ("call_id", self.call_id),
            ("toolkit_name", self.toolkit_name),
            ("function_name", self.function_name),
        )
        record.update({key: value for key, value in optional_fields if value is not None})
        return cast("_ToolCallRecordDict", record)


def _unrepresentable_placeholder(value: object) -> str:
    return f"<unrepresentable: {type(value).__name__}>"


def _safe_str(value: object) -> str:
    try:
        return str(value)
    except BaseException:
        return _unrepresentable_placeholder(value)


def sanitize_failure_text(value: str, *, max_length: int = _MAX_STRING_LENGTH) -> str:
    """Redact common secret-bearing text patterns from one failure payload."""
    return redact_sensitive_text(value, max_length=max_length)


def sanitize_failure_value(
    value: object,
    *,
    depth: int = 0,
    token_placeholders: dict[str, str] | None = None,
) -> _JsonValue:
    """Recursively redact and bound one value for durable failure logging, or for review with ``token_placeholders``."""
    max_depth = max(_MAX_REDACTION_DEPTH - depth, 0) if depth > 0 else _MAX_REDACTION_DEPTH
    return redact_sensitive_data(
        value,
        max_string_length=_MAX_STRING_LENGTH,
        max_collection_items=_MAX_COLLECTION_ITEMS,
        max_depth=max_depth,
        token_placeholders=token_placeholders,
    )


def _sanitize_duration_ms(duration_ms: float) -> float:
    if not math.isfinite(duration_ms):
        return 0.0
    return round(duration_ms, 2)


def _safe_error_message(error: BaseException, text_mask: Callable[[str], str] | None = None) -> str:
    message = _safe_str(error)
    return sanitize_failure_text(text_mask(message) if text_mask is not None else message)


def _safe_traceback(error: BaseException, text_mask: Callable[[str], str] | None = None) -> str:
    try:
        formatted_traceback = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    except BaseException:
        formatted_traceback = _unrepresentable_placeholder(error)
    if text_mask is not None:
        formatted_traceback = text_mask(formatted_traceback)
    return sanitize_failure_text(formatted_traceback, max_length=_MAX_TRACEBACK_LENGTH)


def _build_tool_failure_record(
    *,
    tool_name: str,
    arguments: dict[str, object],
    error: BaseException | str,
    timing: ToolCallTiming,
    agent_name: str | None,
    channel: str | None,
    room_id: str | None,
    thread_id: str | None,
    reply_to_event_id: str | None,
    requester_id: str | None,
    session_id: str | None,
    correlation_id: str,
    origin: BackgroundScriptToolOrigin | None = None,
    text_mask: Callable[[str], str] | None = None,
) -> _ToolCallRecord:
    """Build one sanitized durable record for a failing tool call."""
    return _ToolCallRecord(
        timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        tool_name=tool_name,
        agent_name=agent_name,
        channel=channel,
        room_id=room_id,
        thread_id=thread_id,
        reply_to_event_id=reply_to_event_id,
        requester_id=requester_id,
        session_id=session_id,
        correlation_id=correlation_id,
        arguments=sanitize_failure_value(arguments),
        success=False,
        timing=timing,
        **_error_record_fields(error, text_mask),
        **_origin_record_fields(origin),
    )


def _build_tool_success_record(
    *,
    tool_name: str,
    arguments: dict[str, object],
    result: object,
    timing: ToolCallTiming,
    agent_name: str | None,
    channel: str | None,
    room_id: str | None,
    thread_id: str | None,
    reply_to_event_id: str | None,
    requester_id: str | None,
    session_id: str | None,
    correlation_id: str,
    origin: BackgroundScriptToolOrigin | None = None,
) -> _ToolCallRecord:
    """Build one sanitized durable record for a successful tool call."""
    return _ToolCallRecord(
        timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        tool_name=tool_name,
        agent_name=agent_name,
        channel=channel,
        room_id=room_id,
        thread_id=thread_id,
        reply_to_event_id=reply_to_event_id,
        requester_id=requester_id,
        session_id=session_id,
        correlation_id=correlation_id,
        arguments=sanitize_failure_value(arguments),
        success=True,
        timing=timing,
        result=sanitize_failure_value(result),
        **_origin_record_fields(origin),
    )


def _error_record_fields(error: BaseException | str, text_mask: Callable[[str], str] | None = None) -> dict[str, str]:
    """Return what a failure record says about its cause: the error's type, message, and traceback, or the text alone.

    A call that answered with a failed outcome raised nothing, so its record holds only the text it answered with.
    """
    if isinstance(error, str):
        return {"error_message": sanitize_failure_text(text_mask(error) if text_mask is not None else error)}
    return {
        "error_type": type(error).__name__,
        "error_message": _safe_error_message(error, text_mask),
        "traceback": _safe_traceback(error, text_mask),
    }


def _origin_record_fields(origin: BackgroundScriptToolOrigin | None) -> dict[str, str | None]:
    """Return durable audit fields for a typed automation origin."""
    if origin is None:
        return {
            "origin": None,
            "run_id": None,
            "call_id": None,
            "toolkit_name": None,
            "function_name": None,
        }
    return {
        "origin": "background_script",
        "run_id": origin.run_id,
        "call_id": origin.call_id,
        "toolkit_name": origin.toolkit_name,
        "function_name": origin.function_name,
    }


@dataclass(frozen=True, slots=True)
class _LogItem:
    path: Path
    line: str


@dataclass(frozen=True, slots=True)
class _DrainItem:
    close_path: Path | None
    done: Event


@dataclass(frozen=True, slots=True)
class _StopItem:
    pass


class _RotatingLogFile(RotatingFileHandler):
    """A lazy rotating file owned by the writer, not the process-wide logging configuration."""

    def __init__(self, path: Path) -> None:
        # Even unattached handlers are registered by logging.Handler. Remove this one before dictConfig can close it.
        with logging._lock:  # ty: ignore[missing-attribute]
            super().__init__(
                path,
                maxBytes=_TOOL_CALL_LOG_MAX_BYTES,
                backupCount=_TOOL_CALL_LOG_BACKUPS,
                encoding="utf-8",
                delay=True,
            )
            logging._removeHandlerRef(ref(self))  # ty: ignore[missing-attribute]
        self.setFormatter(logging.Formatter("%(message)s"))

    def _open(self) -> TextIOWrapper:
        Path(self.baseFilename).parent.mkdir(parents=True, exist_ok=True)
        return super()._open()

    @override
    def handleError(self, record: logging.LogRecord) -> None:
        """Propagate the write failure to the writer without touching stderr."""
        raise  # noqa: PLE0704 - called from logging's exception handlers


type _DropNotice = tuple[Path, int]
type _WriteFailure = tuple[Path, str, int]
type _Notices = tuple[_DropNotice | None, _WriteFailure | None]


def _main_log_is_queued() -> bool:
    """Check that structlog can hand records to queues without writing to a stream on the caller."""
    if not isinstance(structlog.get_config()["logger_factory"], structlog.stdlib.LoggerFactory):
        return False
    if not _stdlib_logger.isEnabledFor(logging.WARNING):
        return False
    handlers: list[logging.Handler] = []
    current: logging.Logger | None = _stdlib_logger
    while current is not None:
        handlers.extend(h for h in current.handlers if h.level <= logging.WARNING)
        current = current.parent if current.propagate else None
    return bool(handlers) and all(isinstance(h, QueueHandler) and isinstance(h.queue, SimpleQueue) for h in handlers)


def _report_notices(dropped: _DropNotice | None, write_failure: _WriteFailure | None) -> None:
    if dropped is not None:
        path, count = dropped
        with suppress(Exception):
            contextvars.Context().run(
                logger.warning,
                "Tool call log dropped records while its writes were stalled",
                first_dropped_path=str(path),
                dropped_records=count,
            )
    if write_failure is not None:
        path, error, count = write_failure
        with suppress(Exception):
            contextvars.Context().run(
                logger.warning,
                "Tool call log dropped records due to write errors",
                first_failed_path=str(path),
                first_error=error,
                dropped_records=count,
            )


class _ToolCallLogWriter:
    """One process-wide writer; callers enqueue without waiting on filesystem I/O."""

    def __init__(self) -> None:
        self._queue = SimpleQueue[_LogItem | _DrainItem | _StopItem]()
        self._lock = RLock()
        self._thread: Thread | None = None
        self._atexit_registered = False
        self._exiting = False
        self._pending_records = 0
        self._pending_by_path: defaultdict[Path, int] = defaultdict(int)
        self._dropping = False
        self._dropped_records = 0
        self._first_dropped_path: Path | None = None
        self._handlers: dict[Path, _RotatingLogFile] = {}
        self._failed_writes = 0
        self._first_write_failure: tuple[Path, str] | None = None
        self._write_failure_reported = False

    def append(self, path: Path, line: str) -> None:
        """Accept a line or drop it until the backlog has completely caught up."""
        with self._lock:
            if self._exiting:
                return
            notices = self._take_notices()
            if self._dropping or self._pending_records >= _MAX_QUEUED_TOOL_CALL_RECORDS:
                self._dropping = True
                self._dropped_records += 1
                if self._first_dropped_path is None:
                    self._first_dropped_path = path
            else:
                if self._thread is None:
                    thread = Thread(target=self._run, name="mindroom-tool-call-log-writer", daemon=True)
                    thread.start()
                    self._thread = thread
                    if not self._atexit_registered:
                        atexit.register(self._close_at_exit)
                        self._atexit_registered = True
                self._pending_records += 1
                self._pending_by_path[path] += 1
                self._queue.put(_LogItem(path, line))
        _report_notices(*notices)

    def _take_notices(self) -> _Notices:
        # Caller holds the lock. Keep notices until we can report without calling a synchronous sink.
        has_dropped = not self._pending_records and self._dropped_records > 0
        has_write_failure = self._first_write_failure is not None and not self._write_failure_reported
        if not has_dropped and not has_write_failure:
            return None, None
        if not _main_log_is_queued():
            return None, None
        dropped = None
        if has_dropped and self._first_dropped_path is not None:
            dropped = (self._first_dropped_path, self._dropped_records)
            self._dropped_records = 0
            self._first_dropped_path = None
        write_failure = None
        if has_write_failure and self._first_write_failure is not None:
            write_failure = (*self._first_write_failure, self._failed_writes)
            self._first_write_failure = None
            self._failed_writes = 0
            self._write_failure_reported = True
        return dropped, write_failure

    def _close_handlers(self, path: Path | None) -> None:
        with self._lock:
            handlers = list(self._handlers.values()) if path is None else [self._handlers.pop(path, None)]
            if path is None:
                self._handlers.clear()
        for handler in handlers:
            if handler is not None:
                with suppress(Exception):
                    handler.close()

    def _write(self, item: _LogItem) -> None:
        try:
            handler = self._handlers.get(item.path)
            if handler is None:
                handler = _RotatingLogFile(item.path)
                with self._lock:
                    self._handlers[item.path] = handler
            handler.emit(logging.makeLogRecord({"msg": item.line, "levelno": logging.INFO, "levelname": "INFO"}))
        except Exception as error:
            with self._lock:
                if self._write_failure_reported:
                    return
                self._failed_writes += 1
                if self._first_write_failure is None:
                    self._first_write_failure = (item.path, _safe_error_message(error))

    def _run(self) -> None:
        try:
            while not isinstance(item := self._queue.get(), _StopItem):
                try:
                    if isinstance(item, _LogItem):
                        self._write(item)
                    elif item.close_path is not None:
                        self._close_handlers(item.close_path)
                finally:
                    if isinstance(item, _LogItem):
                        with self._lock:
                            self._pending_records -= 1
                            self._pending_by_path[item.path] -= 1
                            if not self._pending_by_path[item.path]:
                                del self._pending_by_path[item.path]
                            if not self._pending_records:
                                self._dropping = False
                    else:
                        item.done.set()
        finally:
            self._close_handlers(None)
            with self._lock:
                while not self._queue.empty():
                    if isinstance(item := self._queue.get_nowait(), _DrainItem):
                        item.done.set()
                self._pending_records = 0
                self._pending_by_path.clear()
                self._dropping = False
                self._thread = None

    def sync(self, item: _DrainItem | _StopItem) -> _Notices:
        """Wait for the requested drain or full stop, returning notices outside the writer thread."""
        with self._lock:
            path = item.close_path if isinstance(item, _DrainItem) else None
            if path is not None and path not in self._pending_by_path and path not in self._handlers:
                return self._take_notices()
            thread = self._thread
            if thread is not None:
                self._queue.put(item)
        if thread is not None:
            if isinstance(item, _DrainItem):
                item.done.wait()
            else:
                thread.join()
        with self._lock:
            if isinstance(item, _StopItem):
                if self._exiting:
                    return None, None
                if self._thread is None:
                    atexit.unregister(self._close_at_exit)
                    self._atexit_registered = False
                    self._dropped_records = 0
                    self._first_dropped_path = None
                    self._failed_writes = 0
                    self._first_write_failure = None
                    self._write_failure_reported = False
            return self._take_notices()

    def _close_at_exit(self) -> None:
        with self._lock:
            self._exiting = True
        self.sync(_StopItem())


_TOOL_CALL_WRITER = _ToolCallLogWriter()


def _reset_tool_call_writer_after_fork() -> None:
    """Discard inherited writer thread state in a forked child."""
    global _TOOL_CALL_WRITER
    atexit.unregister(_TOOL_CALL_WRITER._close_at_exit)
    _TOOL_CALL_WRITER = _ToolCallLogWriter()


if os.name == "posix":
    os.register_at_fork(after_in_child=_reset_tool_call_writer_after_fork)


def _tool_call_log_path(storage_root: Path) -> Path:
    return storage_root / "tracking" / "tool_calls.jsonl"


async def aclose_tool_call_logs(storage_root: Path) -> None:
    """Drain and close a storage root's tool-call log, even on cancellation."""
    await run_blocking_until_complete(_close_tool_call_logs, storage_root)


def _close_tool_call_logs(storage_root: Path | None = None) -> None:
    """Close one root's file, or stop the shared writer for test isolation."""
    item = _StopItem() if storage_root is None else _DrainItem(_tool_call_log_path(storage_root.resolve()), Event())
    _report_notices(*_TOOL_CALL_WRITER.sync(item))


def _append_tool_call_record(record: _ToolCallRecord, runtime_paths: RuntimePaths) -> None:
    _TOOL_CALL_WRITER.append(
        _tool_call_log_path(runtime_paths.storage_root),
        json.dumps(record.as_dict(), sort_keys=True, allow_nan=False),
    )


def _persist_tool_call_record(
    record: _ToolCallRecord,
    runtime_paths: RuntimePaths | None,
    *,
    outcome: Literal["failure", "success"],
) -> _ToolCallRecord:
    """Append one record to the tool-call log when runtime paths are available; a failed write is only logged."""
    if runtime_paths is None:
        event = f"Skipping tool {outcome} persistence without runtime paths"
        logger.debug(event, tool_name=record.tool_name, correlation_id=record.correlation_id)
        return record
    try:
        _append_tool_call_record(record, runtime_paths)
    except Exception:
        event = f"Failed to persist tool {outcome} record"
        logger.exception(event, tool_name=record.tool_name, correlation_id=record.correlation_id)
    return record


def record_tool_failure(
    *,
    tool_name: str,
    arguments: dict[str, object],
    error: BaseException | str,
    timing: ToolCallTiming,
    agent_name: str | None,
    channel: str | None,
    room_id: str | None,
    thread_id: str | None,
    reply_to_event_id: str | None,
    requester_id: str | None,
    session_id: str | None,
    correlation_id: str,
    runtime_paths: RuntimePaths | None,
    origin: BackgroundScriptToolOrigin | None = None,
    text_mask: Callable[[str], str] | None = None,
) -> _ToolCallRecord:
    """Persist one sanitized tool failure record when runtime paths are available.

    ``error`` is the exception the call raised, or the text of the failed outcome it answered with.
    ``text_mask`` masks scoped secrets in the rendered failure before general redaction and truncation.
    """
    record = _build_tool_failure_record(
        tool_name=tool_name,
        arguments=arguments,
        error=error,
        timing=timing,
        agent_name=agent_name,
        channel=channel,
        room_id=room_id,
        thread_id=thread_id,
        reply_to_event_id=reply_to_event_id,
        requester_id=requester_id,
        session_id=session_id,
        correlation_id=correlation_id,
        origin=origin,
        text_mask=text_mask,
    )
    return _persist_tool_call_record(record, runtime_paths, outcome="failure")


def record_tool_success(
    *,
    tool_name: str,
    arguments: dict[str, object],
    result: object,
    timing: ToolCallTiming,
    agent_name: str | None,
    channel: str | None,
    room_id: str | None,
    thread_id: str | None,
    reply_to_event_id: str | None,
    requester_id: str | None,
    session_id: str | None,
    correlation_id: str,
    runtime_paths: RuntimePaths | None,
    origin: BackgroundScriptToolOrigin | None = None,
) -> _ToolCallRecord:
    """Persist one sanitized tool success record when runtime paths are available."""
    record = _build_tool_success_record(
        tool_name=tool_name,
        arguments=arguments,
        result=result,
        timing=timing,
        agent_name=agent_name,
        channel=channel,
        room_id=room_id,
        thread_id=thread_id,
        reply_to_event_id=reply_to_event_id,
        requester_id=requester_id,
        session_id=session_id,
        correlation_id=correlation_id,
        origin=origin,
    )
    return _persist_tool_call_record(record, runtime_paths, outcome="success")
