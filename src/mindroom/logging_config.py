"""Logging configuration for mindroom using structlog."""

from __future__ import annotations

import atexit
import contextvars
import logging
import logging.config
import logging.handlers
import os
import queue
import re
import sys
import traceback
from contextlib import suppress
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from threading import Event, Lock
from typing import TYPE_CHECKING, cast
from weakref import WeakSet

import structlog

from mindroom.redaction import REDACTED, REPORT_VIEW_LINK_SEGMENT, redact_log_event, redact_sensitive_text

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from io import TextIOWrapper
    from types import TracebackType
    from typing import TextIO

    from structlog.typing import ExceptionRenderer, ExcInfo, Processor

    from mindroom.constants import RuntimePaths

__all__ = [
    "bound_log_context",
    "configure_default_logging",
    "current_log_file",
    "exception_frames",
    "get_logger",
    "queued_rotating_file_handler",
    "setup_logging",
    "setup_subprocess_logging",
    "subprocess_logging_env",
    "use_library_logging",
    "uses_default_logging",
]

_LOG_LEVEL_ENV = "LOG_LEVEL"
_LOG_FORMAT_ENV = "MINDROOM_LOG_FORMAT"
_LOGGER_LEVELS_ENV = "MINDROOM_LOGGER_LEVELS"


_DEFAULT_LOGGER_LEVELS = {
    # Reduce verbosity of nio (Matrix) library by default.
    "nio": "WARNING",
    "nio.client": "WARNING",
    # Matrix crypto decrypt warnings can arrive in bursts when sessions are
    # missing. Keep them available through MINDROOM_LOGGER_LEVELS when needed.
    "nio.crypto": "ERROR",
    "nio.responses": "WARNING",
}


class _NioValidationFilter(logging.Filter):
    """Filter out harmless nio validation warnings that confuse AI agents."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Filter out specific nio validation warnings.

        Returns:
            False to suppress the log record, True to keep it

        """
        # Filter out only the specific user_id and room_id validation warnings from nio
        if record.name == "nio.responses":
            msg = record.getMessage()
            if "Error validating response: 'user_id' is a required property" in msg:
                # This warning occurs when Matrix server responses don't include user_id
                # which happens during registration checks. It's harmless.
                return False
            if "Error validating response: 'room_id' is a required property" in msg:
                # Similar harmless warning for room_id
                return False
        return True


class _Mem0KeywordSearchFilter(logging.Filter):
    """Drop Mem0's advice to leave Chroma, which it logs for every memory MindRoom builds."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Return False for Mem0's Chroma keyword-search warning and True for every other record.

        Chroma is the only vector store MindRoom configures, so the advice to switch to another one cannot be
        followed, and MindRoom builds a Mem0 memory for every memory operation.
        """
        return not (
            record.name == "mem0.memory.main"
            and record.getMessage().startswith("The 'chroma' vector store does not support keyword search.")
        )


_REPORT_VIEW_LINK_PATH = re.compile(rf"(?P<report>/reports/public/[^/]+/){REPORT_VIEW_LINK_SEGMENT.pattern}(?=/|$)")
_HTTP_ACCESS_TARGET = re.compile(r' - "[^\s"]+ (?P<target>[^\s"]+)(?= HTTP/)')


def _scrub_request_target(target: str) -> str:
    """Keep the path for diagnosis, without the query or signed report viewing capability."""
    return _REPORT_VIEW_LINK_PATH.sub(rf"\g<report>{REDACTED}", target.partition("?")[0])


def _scrub_request_record(record: logging.LogRecord) -> bool:
    """Drop raw WebSocket traffic and scrub credentials from logged request targets."""
    message = record.msg if isinstance(record.msg, str) else ""
    # The websockets library logs each raw handshake line, header, and frame on uvicorn's error logger at DEBUG.
    if message.startswith(("< ", "> ")):
        return False
    # Uvicorn logs each HTTP request's target, its path with query, as the third argument of an access line,
    # and each WebSocket handshake's as the second argument of a `WebSocket` line on its error logger.
    if record.name == "uvicorn.access":
        target = 2
    elif message.startswith('%s - "WebSocket %s"'):
        target = 1
    else:
        return True
    if isinstance(record.args, tuple) and len(record.args) > target:
        args = list(record.args)
        args[target] = _scrub_request_target(str(args[target]))
        record.args = tuple(args)
    elif record.name == "uvicorn.access":
        message = record.getMessage()
        if request := _HTTP_ACCESS_TARGET.search(message):
            start, end = request.span("target")
            record.msg = message[:start] + _scrub_request_target(request["target"]) + message[end:]
            record.args = ()
    return True


class _RedactingExceptionFormatter:
    """Render exceptions normally, then redact credential-bearing text."""

    def __init__(self, formatter: ExceptionRenderer) -> None:
        self._formatter = formatter

    def __call__(self, sio: TextIO, exc_info: ExcInfo) -> None:
        buffer = StringIO()
        self._formatter(buffer, exc_info)
        sio.write(redact_sensitive_text(buffer.getvalue()))


_MISSING = object()


def _redact_log_event_preserving_exc_info(
    logger: object,
    method_name: str,
    event_dict: dict[str, object],
) -> dict[str, object]:
    """Redact event fields without replacing raw exc_info before console rendering."""
    exc_info = event_dict.get("exc_info", _MISSING)
    if exc_info is _MISSING:
        return redact_log_event(logger, method_name, event_dict)

    redacted_input = dict(event_dict)
    redacted_input.pop("exc_info")
    redacted = redact_log_event(logger, method_name, redacted_input)
    redacted["exc_info"] = exc_info
    return redacted


def _hand_rendered_line_to_logger(
    logger: object,
    _method_name: str,
    line: str,
) -> str | tuple[tuple[str], dict[str, None]]:
    """Hand a stdlib logger the rendered line without the exception, whose traceback the line already holds.

    Library logging hands every line to a stdlib logger, and a program can also set structlog's stdlib logger factory
    and keep these processors; `logging.Logger.exception` logs the current exception again unless told there is none.
    """
    if isinstance(logger, logging.Logger):
        return (line,), {"exc_info": None}
    return line


# structlog's builtin console renderer prints Rich tracebacks with every frame's
# locals: resolved config, credentials, subprocess environments. Processes that
# never call `setup_logging`, such as subprocess entrypoints and the sandbox
# runner, log through these processors instead, and so does library logging.
_DEFAULT_PROCESSORS: list[Processor] = [
    structlog.contextvars.merge_contextvars,
    structlog.processors.add_log_level,
    structlog.processors.StackInfoRenderer(),
    structlog.dev.set_exc_info,
    structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S", utc=False),
    cast("Processor", _redact_log_event_preserving_exc_info),
    structlog.dev.ConsoleRenderer(
        colors=False,
        exception_formatter=_RedactingExceptionFormatter(structlog.dev.plain_traceback),
    ),
    cast("Processor", _hand_rendered_line_to_logger),
]


# MindRoom's own processors for library logging, which skip each record below its stdlib logger's level first.
_LIBRARY_PROCESSORS: list[Processor] = [
    structlog.stdlib.filter_by_level,
    structlog.stdlib.PositionalArgumentsFormatter(),
    *_DEFAULT_PROCESSORS,
]
_library_logging = False


def use_library_logging() -> None:
    """Hand MindRoom's records to stdlib logging, where the program's own logging setup decides what shows.

    MindRoom's records keep `_DEFAULT_PROCESSORS`' rendering and redaction, whatever the program configures structlog
    to do. Until the program configures stdlib logging, Python prints only warnings and errors, on stderr.
    """
    global _library_logging
    _library_logging = True


def configure_default_logging() -> None:
    """Restore the logging a process uses until it calls `setup_logging`."""
    structlog.reset_defaults()
    structlog.configure(processors=_DEFAULT_PROCESSORS)


def uses_default_logging() -> bool:
    """Return whether the processors are still the ones `configure_default_logging` installed."""
    return structlog.get_config()["processors"] is _DEFAULT_PROCESSORS


def _normalize_log_level(level: str) -> str:
    normalized = level.strip().upper()
    if normalized not in logging.getLevelNamesMapping():
        msg = f"Unsupported log level: {level!r}"
        raise ValueError(msg)
    return normalized


def _parse_logger_level_overrides(value: str | None) -> dict[str, str]:
    """Parse `logger:LEVEL` entries from MINDROOM_LOGGER_LEVELS."""
    if value is None or not value.strip():
        return {}

    overrides: dict[str, str] = {}
    for raw_entry in value.replace(";", ",").split(","):
        entry = raw_entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            msg = f"Invalid MINDROOM_LOGGER_LEVELS entry {entry!r}; expected logger:LEVEL"
            raise ValueError(msg)
        logger_name, level = (part.strip() for part in entry.split(":", maxsplit=1))
        if not logger_name:
            msg = f"Invalid MINDROOM_LOGGER_LEVELS entry {entry!r}; logger name is empty"
            raise ValueError(msg)
        overrides[logger_name] = _normalize_log_level(level)
    return overrides


def _build_logger_levels(
    *,
    global_level: str,
    override_config: str | None,
    handler_names: list[str],
) -> tuple[str, dict[str, dict[str, object]]]:
    """Build logger config and the handler threshold needed to emit it."""
    level_numbers = logging.getLevelNamesMapping()
    root_level = _normalize_log_level(global_level)
    logger_levels = {
        **_DEFAULT_LOGGER_LEVELS,
        **_parse_logger_level_overrides(override_config),
    }
    handler_level = min((root_level, *logger_levels.values()), key=level_numbers.__getitem__)
    loggers: dict[str, dict[str, object]] = {
        "": {  # Root logger
            "handlers": handler_names,
            "level": root_level,
            "propagate": False,
        },
    }
    loggers.update({logger_name: {"level": logger_level} for logger_name, logger_level in logger_levels.items()})
    return handler_level, loggers


# Several minutes of busy logging at tens of records a second, in a few tens of megabytes at most.
_MAX_QUEUED_LOG_RECORDS = 10_000
type _LogQueue = queue.SimpleQueue[logging.LogRecord | Event]


# A dictConfig can close a handler while its logger still owns it and a drop warning is pending.
_EXIT_DROP_HANDLERS: WeakSet[_QueuedLogHandler] = WeakSet()
_EXIT_DROP_HANDLERS_LOCK = Lock()
_logging_at_exit = False


@atexit.register
def _report_drops_at_exit() -> None:
    """Report external drop notices before closing the queued outputs that could receive them."""
    global _logging_at_exit
    if _logging_at_exit:
        return
    _logging_at_exit = True
    with _EXIT_DROP_HANDLERS_LOCK:
        handlers = list(_EXIT_DROP_HANDLERS)
    for handler in handlers:
        with suppress(Exception):
            handler.flush()


class _LogFile(logging.FileHandler):
    """A log file whose failed reopen is reported like a failed write, so it cannot end the writer thread."""

    def emit(self, record: logging.LogRecord) -> None:
        """Append the record, reopening the file first if it was closed."""
        try:
            super().emit(record)
        except Exception:
            self.handleError(record)


class _RotatingLogFile(logging.handlers.RotatingFileHandler):
    """A rotating file whose directory and stream are opened lazily by the writer."""

    def _open(self) -> TextIOWrapper:
        Path(self.baseFilename).parent.mkdir(parents=True, exist_ok=True)
        return super()._open()

    def emit(self, record: logging.LogRecord) -> None:
        """Report filesystem failures without stopping the writer."""
        try:
            super().emit(record)
        except Exception:
            self.handleError(record)


class _LogQueueListener(logging.handlers.QueueListener):
    """Acknowledge flush markers without forwarding them to the output."""

    def handle(self, record: logging.LogRecord | Event) -> None:
        """Write a record or signal that all earlier records have been handled."""
        if isinstance(record, Event):
            record.set()
        else:
            super().handle(record)


class _QueuedLogHandler(logging.handlers.QueueHandler):
    """Format records on the logging thread and write them to stderr or the log file from a writer thread.

    A slow stderr reader, such as journald or a container log driver under load, or a log directory on a network file
    system can stall writes for seconds to minutes, and a write on the event loop would stall every agent with it.
    Formatting stays on the logging thread, so records keep their bound context and timestamps.
    The queue is capped so a long stall cannot grow memory without limit: from the cap until the writer has caught up,
    records skip the stalled output only, and a warning reports how many it skipped.
    """

    # logging.shutdown holds our lock and calls close(), which drains without issuing external warnings.
    flushOnClose = False  # noqa: N815

    def __init__(
        self,
        target: logging.Handler,
        output: str,
        *,
        on_dropped_records: Callable[[int], None] | None = None,
    ) -> None:
        # Unlike `queue.Queue`, `SimpleQueue` is reentrant, so a finalizer that logs during a put cannot deadlock it.
        super().__init__(queue.SimpleQueue())
        self._target = target
        self.output = output
        self._dropped_records = 0
        self._on_dropped_records = on_dropped_records
        self._pending_drop_notice = 0
        self._atexit_registered = False
        if on_dropped_records is not None:
            with _EXIT_DROP_HANDLERS_LOCK:
                _EXIT_DROP_HANDLERS.add(self)

    @classmethod
    def to_file(cls, filename: str, mode: str, encoding: str) -> _QueuedLogHandler:
        """Queue records for a log file."""
        return cls(_LogFile(filename, mode=mode, encoding=encoding), "log file")

    @classmethod
    def to_stderr(cls, stream: TextIO) -> _QueuedLogHandler:
        """Queue records for stderr."""
        return cls(logging.StreamHandler(stream), "stderr")

    def handle(self, record: logging.LogRecord) -> bool:
        """Queue a record and report any resumed output without holding the handler lock."""
        if self._on_dropped_records is None:
            return super().handle(record)
        assert self.lock is not None
        with self.lock:
            result = super().handle(record)
            dropped, self._pending_drop_notice = self._pending_drop_notice, 0
        self._report_dropped_records(dropped)
        return bool(result)

    def enqueue(self, record: logging.LogRecord) -> None:
        """Queue the formatted record, or count it as dropped from the cap until the writer has caught up."""
        if _logging_at_exit:
            # At exit we cannot start threads. Drain earlier records, then write the warning directly.
            self._drain()
            self._target.handle(record)
            return
        queued_records = cast("_LogQueue", self.queue).qsize()
        if queued_records >= _MAX_QUEUED_LOG_RECORDS or (self._dropped_records and queued_records):
            self._dropped_records += 1
            return
        if self.listener is None:
            # Any `dictConfig` closes every handler, even one it leaves on the root logger, and a closed `FileHandler`
            # reopens on its next record; this writer starts again the same way.
            listener = _LogQueueListener(self.queue, self._target)
            listener.start()
            self.listener = listener
            # A later dictConfig drops this handler from the list logging.shutdown closes at exit.
            if not self._atexit_registered:
                atexit.register(self._close_at_exit)
                self._atexit_registered = True
        self._note_dropped_records()
        self.queue.put_nowait(record)

    def _note_dropped_records(self) -> None:
        """Queue the drop note unless this output reports drops separately."""
        if not self._dropped_records:
            return
        if self._on_dropped_records is not None:
            self._pending_drop_notice += self._dropped_records
            self._dropped_records = 0
            return
        note = logging.makeLogRecord(
            {
                "name": __name__,
                "levelno": logging.WARNING,
                "levelname": "WARNING",
                "msg": "Log output dropped records while its writes were stalled",
                "log_output": self.output,
                "dropped_records": self._dropped_records,
            },
        )
        self._dropped_records = 0
        # An empty context keeps the bound fields of whichever task logged next off the note.
        self.queue.put_nowait(contextvars.Context().run(self.prepare, note))

    def _report_dropped_records(self, dropped: int) -> None:
        if dropped and self._on_dropped_records is not None:
            # The callback may log, which can acquire the module lock that dictConfig takes before our lock.
            with suppress(Exception):
                self._on_dropped_records(dropped)

    def _drain(self) -> None:
        if self.listener is not None:
            self._note_dropped_records()
            self.listener.stop()
            self.listener = None

    def flush(self) -> None:
        """Write records already accepted, without blocking producers of the shared rotating file."""
        assert self.lock is not None
        with self.lock:
            if self._on_dropped_records is None:
                self._drain()
                return
            flushed = None if self.listener is None else Event()
            if flushed is not None:
                self.queue.put_nowait(flushed)
        # Queue the marker before any later records, but never hold the producer lock while waiting for it.
        if flushed is not None:
            flushed.wait()
        with self.lock:
            if cast("_LogQueue", self.queue).empty():
                self._note_dropped_records()
            dropped, self._pending_drop_notice = self._pending_drop_notice, 0
        self._report_dropped_records(dropped)

    def _close_at_exit(self) -> None:
        # Run the reporting drain before whichever sink's exit hook runs first.
        _report_drops_at_exit()
        with suppress(Exception):
            self.close()

    def close(self) -> None:
        """Write every queued record, then close the output."""
        assert self.lock is not None
        with self.lock:
            # Leave external warnings for flush(), a later record, or the process-exit drain.
            self._drain()
            if self._atexit_registered:
                atexit.unregister(self._close_at_exit)
                self._atexit_registered = False
        with suppress(Exception):
            self._target.close()
        super().close()


def queued_rotating_file_handler(
    path: Path,
    *,
    max_bytes: int,
    backup_count: int,
    on_dropped_records: Callable[[int], None],
) -> logging.Handler:
    """Write to a lazily opened UTF-8 rotating file and report dropped records separately."""
    target = _RotatingLogFile(path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8", delay=True)
    return _QueuedLogHandler(target, str(path), on_dropped_records=on_dropped_records)


def _flush_logs_before_excepthook(
    exc_type: type[BaseException],
    exc: BaseException,
    tb: TracebackType | None,
) -> None:
    """Write queued stderr records before the traceback of an uncaught exception, which would otherwise come first.

    The log file drains at exit, so a stalled file cannot hold back the traceback.
    """
    for handler in logging.getLogger().handlers:
        if isinstance(handler, _QueuedLogHandler) and handler.output == "stderr":
            handler.flush()
    assert _previous_excepthook is not None
    _previous_excepthook(exc_type, exc, tb)


_previous_excepthook: Callable[[type[BaseException], BaseException, TracebackType | None], object] | None = None


_current_log_file: Path | None = None


def setup_logging(
    *,
    level: str = "INFO",
    runtime_paths: RuntimePaths,
) -> None:
    """Configure structlog for mindroom with file and console output.

    Args:
        level: Minimum logging level (e.g., "DEBUG", "INFO", "WARNING", "ERROR")
        runtime_paths: Explicit runtime context that determines the log directory

    """
    # Create logs directory if it doesn't exist
    logs_dir = runtime_paths.storage_root / "logs"
    logs_dir.mkdir(exist_ok=True, parents=True)

    # Create timestamped log file
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    log_file = logs_dir / f"mindroom_{timestamp}.log"

    renderer_name = _configure_logging(level=level, log_file=log_file)
    global _current_log_file
    _current_log_file = log_file

    # Log startup message
    logger = get_logger(__name__)
    logger.info("Logging initialized", log_file=str(log_file), level=level, log_format=renderer_name)


def subprocess_logging_env() -> dict[str, str]:
    """Return the environment that makes `setup_subprocess_logging` in a child log like this process."""
    # The root level also reflects `mindroom run --log-level`, which never reaches the environment.
    return {
        _LOG_LEVEL_ENV: logging.getLevelName(logging.getLogger().level),
        _LOG_FORMAT_ENV: os.getenv(_LOG_FORMAT_ENV, ""),
        _LOGGER_LEVELS_ENV: os.getenv(_LOGGER_LEVELS_ENV, ""),
    }


def current_log_file() -> Path | None:
    """Return the log file `setup_logging` opened in this process, if any."""
    return _current_log_file


def setup_subprocess_logging(log_file: Path | None = None) -> None:
    """Configure a child process to log to stderr like the parent that built its `subprocess_logging_env`.

    The child writes no log file of its own, so each run does not leave a new file behind.
    A long-lived child can pass the parent's `current_log_file()` to append its records there too.
    """
    _configure_logging(level=os.getenv(_LOG_LEVEL_ENV, "INFO"), log_file=log_file)


def _configure_logging(*, level: str, log_file: Path | None) -> str:
    """Route structlog and stdlib records to stderr and an optional file; return the renderer name."""
    # Shared processors that don't affect output format
    timestamper = structlog.processors.TimeStamper(fmt="iso")
    pre_chain = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.ExtraAdder(),
        timestamper,
        _redact_log_event_preserving_exc_info,
    ]
    log_format = os.getenv(_LOG_FORMAT_ENV, "text").strip().lower()
    use_colors = sys.stderr.isatty() and not os.getenv("NO_COLOR")
    renderer_name = "json" if log_format == "json" else ("colored" if use_colors else "text")
    handler_level, loggers = _build_logger_levels(
        global_level=level,
        override_config=os.getenv(_LOGGER_LEVELS_ENV),
        handler_names=["console", "file"] if log_file is not None else ["console"],
    )

    text_processors = [
        structlog.stdlib.ProcessorFormatter.remove_processors_meta,
        _redact_log_event_preserving_exc_info,
        structlog.dev.ConsoleRenderer(
            colors=False,
            exception_formatter=_RedactingExceptionFormatter(structlog.dev.plain_traceback),
        ),
    ]
    colored_processors = [
        structlog.stdlib.ProcessorFormatter.remove_processors_meta,
        _redact_log_event_preserving_exc_info,
        structlog.dev.ConsoleRenderer(
            colors=True,
            exception_formatter=_RedactingExceptionFormatter(
                structlog.dev.RichTracebackFormatter(
                    # The locals can be very large, so we hide them by default
                    show_locals=False,
                ),
            ),
        ),
    ]
    json_processors = [
        structlog.stdlib.ProcessorFormatter.remove_processors_meta,
        structlog.processors.ExceptionRenderer(),
        redact_log_event,
        structlog.processors.JSONRenderer(),
    ]

    handlers: dict[str, dict[str, object]] = {
        "console": {
            "level": handler_level,
            "()": _QueuedLogHandler.to_stderr,
            "stream": "ext://sys.stderr",
            "formatter": renderer_name,
            "filters": ["nio_validation", "mem0_keyword_search"],
        },
    }
    if log_file is not None:
        handlers["file"] = {
            "level": handler_level,
            "()": _QueuedLogHandler.to_file,
            "filename": str(log_file),
            "mode": "a",
            "encoding": "utf-8",
            "formatter": "json" if renderer_name == "json" else "text",
            "filters": ["nio_validation", "mem0_keyword_search"],
        }

    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "text": {
                    "()": structlog.stdlib.ProcessorFormatter,
                    "processors": text_processors,
                    "foreign_pre_chain": pre_chain,
                },
                "colored": {
                    "()": structlog.stdlib.ProcessorFormatter,
                    "processors": colored_processors,
                    "foreign_pre_chain": pre_chain,
                },
                "json": {
                    "()": structlog.stdlib.ProcessorFormatter,
                    "processors": json_processors,
                    "foreign_pre_chain": pre_chain,
                },
            },
            "filters": {
                "nio_validation": {
                    "()": _NioValidationFilter,
                },
                "mem0_keyword_search": {
                    "()": _Mem0KeywordSearchFilter,
                },
            },
            "handlers": handlers,
            "loggers": loggers,
        },
    )

    # Configure structlog to use stdlib logging
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            timestamper,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.UnicodeDecoder(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    global _previous_excepthook
    if _previous_excepthook is None:
        # Once is enough: Typer installs its own hook before running the command that sets up logging.
        _previous_excepthook, sys.excepthook = sys.excepthook, _flush_logs_before_excepthook
    return renderer_name


def exception_frames(error: BaseException) -> list[str]:
    """Return an exception's stack locations without its message, source lines, or locals."""
    return [
        f"{Path(frame.filename).name}:{frame.lineno} ({frame.name})"
        for frame in traceback.extract_tb(error.__traceback__)
    ]


class _Logger:
    """A logger that follows structlog's configuration, or after `use_library_logging` MindRoom's own processors."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._configured_logger = structlog.get_logger(name)

    def __reduce__(self) -> tuple[type[_Logger], tuple[str]]:
        """Pickle and copy by name, since `__getattr__` cannot serve a copy whose attributes are not set yet."""
        return _Logger, (self._name,)

    def __getattr__(self, attribute: str) -> object:
        if _library_logging:
            # Built here rather than from structlog's configuration, which the program owns and may set to anything.
            logger = structlog.stdlib.BoundLogger(logging.getLogger(self._name), _LIBRARY_PROCESSORS, {})
            return getattr(logger, attribute)
        return getattr(self._configured_logger, attribute)


def get_logger(name: str = __name__) -> structlog.stdlib.BoundLogger:
    """Get a structlog logger instance.

    Args:
        name: Logger name (typically __name__)

    Returns:
        A structlog logger, which logs through MindRoom's own processors after `use_library_logging`

    """
    return cast("structlog.stdlib.BoundLogger", _Logger(name))


def bound_log_context(**context: object) -> AbstractContextManager[None]:
    """Temporarily bind structured log fields for the current async/task scope."""
    return structlog.contextvars.bound_contextvars(**context)


if not structlog.is_configured():
    configure_default_logging()
# A logger's filters outlast every later `dictConfig`, such as the one each uvicorn server runs as it starts,
# so every server in a process that imports this module keeps these.
logging.getLogger("uvicorn.access").addFilter(_scrub_request_record)
logging.getLogger("uvicorn.error").addFilter(_scrub_request_record)
