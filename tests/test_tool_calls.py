"""Tests for durable tool failure logging."""

from __future__ import annotations

import asyncio
import json
import logging.config
import os
import queue
import subprocess
import sys
import threading
import traceback
from logging.handlers import QueueHandler
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import structlog
from structlog.testing import capture_logs

from mindroom import logging_config
from mindroom.constants import tracking_dir
from mindroom.tool_system import tool_calls
from mindroom.tool_system.tool_calls import (
    ToolCallTiming,
    record_tool_failure,
    record_tool_success,
)
from tests.runtime_fixture_helpers import flush_tool_call_logs, test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import TextIO

    from mindroom.constants import RuntimePaths


class _BadStr:
    def __str__(self) -> str:
        msg = "str disabled"
        raise RuntimeError(msg)


class _BadRepr:
    def __repr__(self) -> str:
        msg = "repr disabled"
        raise RuntimeError(msg)


class _BrokenError(RuntimeError):
    def __str__(self) -> str:
        msg = "str disabled"
        raise RuntimeError(msg)


def test_record_tool_failure_redacts_nested_arguments_and_urls() -> None:
    """Nested mappings, tokens, and URL credentials should be sanitized in persisted records."""
    error = RuntimeError("payload={'api_key': 'secret-value'}")
    record = record_tool_failure(
        tool_name="demo",
        arguments={
            "path": "notes.txt",
            "nested": {
                "api_key": "secret-value",
                "items": [
                    {"url": "https://alice:secret@example.com/private"},
                    {"authorization": "Bearer hidden-token"},
                ],
            },
            "tokens": [{"refresh_token": "refresh-secret"}],
        },
        error=error,
        timing=ToolCallTiming(result_ready_ms=12.345),
        agent_name="code",
        channel="matrix",
        room_id="!room:localhost",
        thread_id="$resolved-thread",
        reply_to_event_id="$reply",
        requester_id="@user:localhost",
        session_id="session-1",
        correlation_id="corr-1",
        runtime_paths=None,
    )

    assert record.arguments == {
        "path": "notes.txt",
        "nested": {
            "api_key": "***redacted***",
            "items": [
                {"url": "https://***@example.com/private"},
                {"authorization": "***redacted***"},
            ],
        },
        "tokens": [{"refresh_token": "***redacted***"}],
    }
    assert "secret-value" not in record.error_message
    assert "***redacted***" in record.error_message


def test_a_failed_answer_s_record_holds_only_its_redacted_text() -> None:
    """A call that answered with a failed outcome raised nothing, so its record has no error type or traceback."""
    record = record_tool_failure(
        tool_name="run_scheduled_call",
        arguments={"task_id": "task-1"},
        error="❌ Scheduled call `task-1` failed: GET https://alice:secret@example.com/private returned 403",
        timing=ToolCallTiming(result_ready_ms=1.0),
        agent_name="code",
        channel="matrix",
        room_id="!room:localhost",
        thread_id="$resolved-thread",
        reply_to_event_id=None,
        requester_id="@user:localhost",
        session_id="session-1",
        correlation_id="corr-1",
        runtime_paths=None,
    )

    stored = record.as_dict()
    assert stored["success"] is False
    assert stored["error_message"] == (
        "❌ Scheduled call `task-1` failed: GET https://***@example.com/private returned 403"
    )
    assert {"error_type", "traceback", "result"}.isdisjoint(stored)


def test_sanitize_failure_text_redacts_url_credentials() -> None:
    """Credential-bearing HTTP(S) URLs should be masked in free-form error text."""
    sanitized = tool_calls.sanitize_failure_text("clone failed for https://alice:secret@example.com/private.git")
    assert sanitized == "clone failed for https://***@example.com/private.git"


def test_sanitize_failure_text_redacts_signed_url_query_credentials() -> None:
    """Signed query-string credentials should be redacted alongside basic-auth URL credentials."""
    sanitized = tool_calls.sanitize_failure_text(
        "fetch failed for "
        "https://alice:secret@example.com/private?"
        "sig=azure-secret&X-Amz-Signature=s3-signature&X-Amz-Credential=s3-credential"
        "&X-Amz-Security-Token=session-token&api_key=query-secret&keep=1",
    )

    assert sanitized == (
        "fetch failed for "
        "https://***@example.com/private?"
        "sig=***redacted***&X-Amz-Signature=***redacted***&X-Amz-Credential=***redacted***"
        "&X-Amz-Security-Token=***redacted***&api_key=***redacted***&keep=1"
    )


def test_sanitize_failure_text_redacts_gcs_signed_url_query_credentials() -> None:
    """Google Cloud Storage signed URL query credentials should be redacted."""
    sanitized = tool_calls.sanitize_failure_text(
        "fetch failed for "
        "https://storage.googleapis.com/bucket/object?"
        "X-Goog-Credential=gcs-credential&X-Goog-Signature=gcs-signature"
        "&GoogleAccessId=service-account@example.com&X-Goog-Algorithm=GOOG4-RSA-SHA256",
    )

    assert sanitized == (
        "fetch failed for "
        "https://storage.googleapis.com/bucket/object?"
        "X-Goog-Credential=***redacted***&X-Goog-Signature=***redacted***"
        "&GoogleAccessId=***redacted***&X-Goog-Algorithm=GOOG4-RSA-SHA256"
    )


@pytest.mark.parametrize(
    ("url", "expected_query"),
    [
        (
            "https://storage.googleapis.com/bucket/object?"
            "GoogleAccessId=service-account@example.com&Expires=123&Signature=gcs-v2-signature",
            "GoogleAccessId=***redacted***&Expires=123&Signature=***redacted***",
        ),
        (
            "https://example-bucket.s3.amazonaws.com/object?"
            "AWSAccessKeyId=AKIAIOSFODNN7EXAMPLE&Expires=123&Signature=s3-v2-signature",
            "AWSAccessKeyId=***redacted***&Expires=123&Signature=***redacted***",
        ),
    ],
)
def test_sanitize_failure_text_redacts_v2_signed_url_query_credentials(url: str, expected_query: str) -> None:
    """Legacy GCS and S3 V2 signed URL query credentials should be redacted."""
    sanitized = tool_calls.sanitize_failure_text(f"fetch failed for {url}")

    assert sanitized == f"fetch failed for {url.split('?', 1)[0]}?{expected_query}"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Incorrect API key provided: sk-secret123", "Incorrect API key provided: ***redacted***"),
        ("Invalid API key sk-secret123", "Invalid API key ***redacted***"),
        ("Bearer abc123", "Bearer ***redacted***"),
        ("Authorization header Bearer abc123", "Authorization header Bearer ***redacted***"),
        ("Bearer token abc123 expired", "Bearer token ***redacted*** expired"),
        (
            "sk-secret123 pk-secret456 xoxb-secret789 xoxp-secret000",
            "***redacted*** ***redacted*** ***redacted*** ***redacted***",
        ),
    ],
)
def test_sanitize_failure_text_redacts_common_sdk_secret_phrasings(raw: str, expected: str) -> None:
    """Common SDK authentication errors should not leak tokens into durable logs."""
    assert tool_calls.sanitize_failure_text(raw) == expected


def test_sanitize_failure_text_redacts_additional_provider_secret_formats() -> None:
    """Provider-specific token formats should be recognized outside generic API-key phrasings."""
    sanitized = tool_calls.sanitize_failure_text(
        "sk_live_secret rk_live_secret ghp_secret github_pat_secret AIzaSySecret",
    )

    assert sanitized == ("***redacted*** ***redacted*** ***redacted*** ***redacted*** ***redacted***")


@pytest.mark.parametrize(
    ("secret_key", "prefixed_key"),
    [
        ("apiKey", "openaiApiKey"),
        ("clientSecret", "oauthClientSecret"),
        ("accessToken", "githubAccessToken"),
        ("refreshToken", "matrixRefreshToken"),
    ],
)
def test_record_tool_failure_redacts_camel_case_and_prefixed_secret_keys(
    secret_key: str,
    prefixed_key: str,
) -> None:
    """CamelCase and prefixed secret keys should redact in structured values and text."""
    record = record_tool_failure(
        tool_name="demo",
        arguments={
            secret_key: "secret-value",
            prefixed_key: "prefixed-secret",
        },
        error=RuntimeError(
            f"{secret_key}=secret-value {prefixed_key}='prefixed-secret' payload={{'{secret_key}': 'secret-value'}}",
        ),
        timing=ToolCallTiming(result_ready_ms=1.0),
        agent_name="code",
        channel="matrix",
        room_id="!room:localhost",
        thread_id="$resolved-thread",
        reply_to_event_id="$reply",
        requester_id="@user:localhost",
        session_id="session-1",
        correlation_id="corr-camel",
        runtime_paths=None,
    )

    assert record.arguments == {
        secret_key: "***redacted***",
        prefixed_key: "***redacted***",
    }
    assert "secret-value" not in record.error_message
    assert "prefixed-secret" not in record.error_message
    assert record.error_message.count("***redacted***") == 3


def test_sanitize_failure_text_redacts_camel_case_secret_assignments() -> None:
    """CamelCase secret assignments should redact across quoted and unquoted forms."""
    sanitized = tool_calls.sanitize_failure_text(
        "apiKey=secret clientSecret='top-secret' accessToken: token-value "
        'refreshToken="refresh-value" openaiApiKey=provider-secret',
    )

    assert sanitized == (
        "apiKey=***redacted*** clientSecret='***redacted***' accessToken: ***redacted*** "
        'refreshToken="***redacted***" openaiApiKey=***redacted***'
    )


@pytest.mark.parametrize(
    "secret_key",
    [
        "secret_key",
        "apiSecretKey",
        "authorization_header",
        "refreshTokenValue",
        "myCustomSecret",
        "id_token",
        "Set-Cookie",
    ],
)
def test_sanitize_failure_redacts_secret_key_suffix_variants(secret_key: str) -> None:
    """Secret-bearing stems should redact even when the key has additional suffix components."""
    assert tool_calls.sanitize_failure_value({secret_key: "topsecret"}) == {
        secret_key: "***redacted***",
    }
    assert tool_calls.sanitize_failure_text(f"{secret_key}=topsecret") == f"{secret_key}=***redacted***"


def test_sanitize_failure_value_replaces_non_finite_floats() -> None:
    """NaN and infinity should be normalized before persistence to JSONL."""
    assert tool_calls.sanitize_failure_value(
        {
            "nan": float("nan"),
            "pos_inf": float("inf"),
            "neg_inf": float("-inf"),
            "finite": 1.5,
        },
    ) == {
        "nan": None,
        "pos_inf": None,
        "neg_inf": None,
        "finite": 1.5,
    }


@pytest.mark.parametrize("duration_ms", [float("nan"), float("inf"), float("-inf")])
def test_record_tool_failure_normalizes_non_finite_duration(duration_ms: float) -> None:
    """Non-finite durations should not break JSON serialization."""
    record = record_tool_failure(
        tool_name="demo",
        arguments={},
        error=RuntimeError("boom"),
        timing=ToolCallTiming(result_ready_ms=duration_ms),
        agent_name="code",
        channel="matrix",
        room_id="!room:localhost",
        thread_id="$resolved-thread",
        reply_to_event_id="$reply",
        requester_id="@user:localhost",
        session_id="session-1",
        correlation_id="corr-duration",
        runtime_paths=None,
    )

    assert record.duration_ms == 0.0


def test_sanitize_failure_value_handles_unrepresentable_keys_and_values() -> None:
    """Custom objects with broken __str__ or __repr__ should not abort sanitization."""
    sanitized = tool_calls.sanitize_failure_value(
        {
            _BadStr(): "kept",
            "value": _BadRepr(),
        },
    )

    assert sanitized == {
        "<unrepresentable: _BadStr>": "kept",
        "value": "<unrepresentable: _BadRepr>",
    }


def test_record_tool_failure_handles_unrepresentable_exception_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exceptions with broken __str__ should still produce a durable record."""
    monkeypatch.setattr(traceback, "format_exception", lambda *_args: (_ for _ in ()).throw(RuntimeError))
    error = _BrokenError()
    record = record_tool_failure(
        tool_name="explode",
        arguments={},
        error=error,
        timing=ToolCallTiming(result_ready_ms=1.0),
        agent_name="code",
        channel="matrix",
        room_id="!room:localhost",
        thread_id="$resolved-thread",
        reply_to_event_id="$reply",
        requester_id="@user:localhost",
        session_id="session-1",
        correlation_id="corr-broken-exception",
        runtime_paths=None,
    )

    assert record.error_type == "_BrokenError"
    assert record.error_message == "<unrepresentable: _BrokenError>"
    assert record.traceback == "<unrepresentable: _BrokenError>"


def test_record_tool_failure_truncates_tracebacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tracebacks should be sanitized before length limits are applied."""
    monkeypatch.setattr(tool_calls, "_MAX_TRACEBACK_LENGTH", 120)

    def explode() -> None:
        msg = "token=secret-value " + ("x" * 200)
        raise RuntimeError(msg)

    try:
        explode()
    except RuntimeError as error:
        record = record_tool_failure(
            tool_name="explode",
            arguments={},
            error=error,
            timing=ToolCallTiming(result_ready_ms=1.0),
            agent_name="code",
            channel="matrix",
            room_id="!room:localhost",
            thread_id="$resolved-thread",
            reply_to_event_id="$reply",
            requester_id="@user:localhost",
            session_id="session-1",
            correlation_id="corr-2",
            runtime_paths=None,
        )

    assert len(record.traceback) == 120
    assert record.traceback.endswith("... [truncated]")
    assert "secret-value" not in record.traceback


def _record_test_call(runtime_paths: RuntimePaths, index: int) -> None:
    record_tool_success(
        tool_name="echo",
        arguments={},
        result=index,
        timing=ToolCallTiming(result_ready_ms=1),
        agent_name=None,
        channel=None,
        room_id=None,
        thread_id=None,
        reply_to_event_id=None,
        requester_id=None,
        session_id=None,
        correlation_id=f"call-{index}",
        runtime_paths=runtime_paths,
    )


type _WriterItem = tool_calls._LogItem | tool_calls._DrainItem | tool_calls._StopItem


class _ObservedQueue(queue.SimpleQueue[_WriterItem]):
    """Signals when a drain is queued or the writer has returned to an empty queue."""

    def __init__(self) -> None:
        super().__init__()
        self.drain_queued = threading.Event()
        self.idle = threading.Event()

    def put(self, item: _WriterItem, block: bool = True, timeout: float | None = None) -> None:
        """Notice markers after they are queued, without altering their ordering."""
        super().put(item, block, timeout)
        if isinstance(item, tool_calls._DrainItem):
            self.drain_queued.set()

    def get(self, block: bool = True, timeout: float | None = None) -> _WriterItem:
        """Signal an empty queue from the writer after the last emit returned."""
        if self.empty():
            self.idle.set()
        return super().get(block, timeout)


@pytest.fixture
def observed_queue(monkeypatch: pytest.MonkeyPatch) -> Iterator[_ObservedQueue]:
    """Stop the writer before restoring the queue it waits on."""
    observed = _ObservedQueue()
    monkeypatch.setattr(tool_calls._TOOL_CALL_WRITER, "_queue", observed)
    yield observed
    tool_calls._close_tool_call_logs()


@pytest.mark.asyncio
async def test_closing_unused_tool_call_log_does_not_wait_for_another_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unused root closes even while another root's write is stalled."""
    root_a = test_runtime_paths(tmp_path / "a")
    root_b = test_runtime_paths(tmp_path / "b")
    stalled, release = threading.Event(), threading.Event()
    emit = tool_calls._RotatingLogFile.emit

    def stall_emit(handler: tool_calls._RotatingLogFile, record: logging.LogRecord) -> None:
        stalled.set()
        assert release.wait(15)
        emit(handler, record)

    monkeypatch.setattr(tool_calls._RotatingLogFile, "emit", stall_emit)
    close_unused = None
    try:
        _record_test_call(root_a, 0)
        assert await asyncio.to_thread(stalled.wait, 5)
        close_unused = asyncio.create_task(tool_calls.aclose_tool_call_logs(root_b.storage_root))
        await asyncio.wait_for(asyncio.shield(close_unused), timeout=5)
    finally:
        release.set()
        if close_unused is not None:
            await close_unused
        await tool_calls.aclose_tool_call_logs(root_a.storage_root)

    assert json.loads((tracking_dir(root_a) / "tool_calls.jsonl").read_text())["result"] == 0


def _drop_warnings(app_log: Path) -> list[dict[str, object]]:
    for handler in logging.getLogger().handlers:
        handler.flush()
    return [record for line in app_log.read_text().splitlines() if "dropped_records" in (record := json.loads(line))]


def _assert_drop_warning(app_log: Path, first_dropped_path: Path, count: int) -> None:
    [warning] = _drop_warnings(app_log)
    assert warning["event"] == "Tool call log dropped records while its writes were stalled"
    assert warning["first_dropped_path"] == str(first_dropped_path)
    assert warning["dropped_records"] == count
    assert {"room_id", "correlation_id"}.isdisjoint(warning)


@pytest.mark.asyncio
@pytest.mark.parametrize("report_on_resume", [False, True], ids=["flush", "resume"])
async def test_stalled_tool_call_log_drops_records_without_blocking_the_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    observed_queue: _ObservedQueue,
    *,
    report_on_resume: bool,
) -> None:
    """A stalled emit and a queued drain leave room for one more record; warning context stays empty."""
    paths = test_runtime_paths(tmp_path)
    first_dropped = test_runtime_paths(tmp_path / "first-dropped")
    second_dropped = test_runtime_paths(tmp_path / "second-dropped")
    log_path = tracking_dir(paths) / "tool_calls.jsonl"
    first_dropped_path = tracking_dir(first_dropped) / "tool_calls.jsonl"
    stalled, release = threading.Event(), threading.Event()
    flush_file = logging.FileHandler.flush
    caller = threading.get_ident()

    def stall_first_flush(handler: logging.FileHandler) -> None:
        if handler.baseFilename == str(log_path) and not stalled.is_set():
            if threading.get_ident() == caller:
                pytest.fail("tool call flushed on the event loop")
            stalled.set()
            assert release.wait(10)
        flush_file(handler)

    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    logging_config.setup_logging(runtime_paths=paths)
    [app_log] = (paths.storage_root / "logs").glob("*.log")
    monkeypatch.setattr(logging.FileHandler, "flush", stall_first_flush)
    monkeypatch.setattr(tool_calls, "_MAX_QUEUED_TOOL_CALL_RECORDS", 2)
    with logging_config.bound_log_context(room_id="!unrelated:localhost", correlation_id="unrelated"):
        flushing = None
        try:
            _record_test_call(paths, 0)
            assert await asyncio.to_thread(stalled.wait, 5)
            observed_queue.idle.clear()
            if not report_on_resume:
                flushing = asyncio.create_task(asyncio.to_thread(flush_tool_call_logs))
                assert await asyncio.to_thread(observed_queue.drain_queued.wait, 5)
                assert not flushing.done()
            _record_test_call(paths, 1)
            _record_test_call(first_dropped, 2)  # The in-flight record and call 1 fill the cap, not the drain marker.
            monkeypatch.setattr(tool_calls, "_MAX_QUEUED_TOOL_CALL_RECORDS", 10)
            _record_test_call(second_dropped, 3)  # Spare capacity does not end this drop period.
            assert (
                tool_calls._TOOL_CALL_WRITER._first_dropped_path,
                tool_calls._TOOL_CALL_WRITER._dropped_records,
            ) == (first_dropped_path, 2)
        finally:
            release.set()
            if flushing is not None:
                await flushing

        if report_on_resume:
            assert await asyncio.to_thread(observed_queue.idle.wait, 5)
            _record_test_call(paths, 4)
            assert _drop_warnings(app_log)  # Reported without an explicit tool-log flush.
        await asyncio.to_thread(flush_tool_call_logs)

    _assert_drop_warning(app_log, first_dropped_path, 2)
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert all(record["tool_name"] == "echo" and record["success"] is True for record in records)
    assert [record["result"] for record in records] == ([0, 1, 4] if report_on_resume else [0, 1])


def test_tool_call_log_does_not_inspect_main_logging_without_notices(tmp_path: Path) -> None:
    """Normal enqueues and drains do not need to inspect structlog or its handlers."""
    paths = test_runtime_paths(tmp_path)
    with patch.object(tool_calls, "_main_log_is_queued") as main_log_is_queued:
        _record_test_call(paths, 0)
        flush_tool_call_logs()

    main_log_is_queued.assert_not_called()


@pytest.mark.parametrize("muted_by", ["logger", "handler"])
def test_tool_call_log_retains_notices_until_a_queue_can_receive_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    muted_by: str,
) -> None:
    """Only handlers eligible for warnings determine whether notices can be reported."""
    structlog.configure(
        processors=[structlog.stdlib.render_to_log_kwargs],
        logger_factory=structlog.stdlib.LoggerFactory(),
    )
    records = queue.SimpleQueue[logging.LogRecord]()
    queued_handler = QueueHandler(records)
    error_handler = logging.StreamHandler()
    error_handler.setLevel(logging.ERROR)
    logging.getLogger().handlers = [queued_handler, error_handler]
    tool_logger = tool_calls._stdlib_logger
    tool_logger.setLevel(logging.WARNING)
    muted = tool_logger if muted_by == "logger" else queued_handler
    paths = test_runtime_paths(tmp_path)
    (tracking_dir(paths) / "tool_calls.jsonl").mkdir(parents=True)

    with patch.object(error_handler, "emit") as emit:
        muted.setLevel(logging.ERROR)
        assert not tool_calls._main_log_is_queued()
        _record_test_call(paths, 0)  # The log path is a directory, so the write fails.
        monkeypatch.setattr(tool_calls, "_MAX_QUEUED_TOOL_CALL_RECORDS", 0)
        _record_test_call(paths, 1)  # A zero cap makes the drop deterministic.
        flush_tool_call_logs()
        assert records.empty()

        muted.setLevel(logging.WARNING)
        assert tool_calls._main_log_is_queued()
        flush_tool_call_logs()

    emit.assert_not_called()
    assert [(record.levelno, record.getMessage()) for record in (records.get_nowait(), records.get_nowait())] == [
        (logging.WARNING, "Tool call log dropped records while its writes were stalled"),
        (logging.WARNING, "Tool call log dropped records due to write errors"),
    ]
    assert records.empty()


def test_tool_call_log_opens_on_the_first_record_on_the_writer_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flushing alone does not start a writer; the first accepted record does mkdir and open off-thread."""
    paths = test_runtime_paths(tmp_path)
    paths.storage_root.mkdir(exist_ok=True)
    log_path = tracking_dir(paths) / "tool_calls.jsonl"
    operations: list[tuple[str, int]] = []
    mkdir, open_file = Path.mkdir, logging.FileHandler._open

    def track_mkdir(path: Path, *args: int, **kwargs: bool) -> None:
        if path == log_path.parent:
            operations.append(("mkdir", threading.get_ident()))
        mkdir(path, *args, **kwargs)

    def track_open(handler: logging.FileHandler) -> TextIO:
        if handler.baseFilename == str(log_path):
            operations.append(("open", threading.get_ident()))
        return open_file(handler)

    monkeypatch.setattr(Path, "mkdir", track_mkdir)
    monkeypatch.setattr(logging.FileHandler, "_open", track_open)
    flush_tool_call_logs()
    assert tool_calls._TOOL_CALL_WRITER._thread is None
    assert not log_path.parent.exists()

    _record_test_call(paths, 0)
    flush_tool_call_logs()

    [(mkdir_op, mkdir_thread), (open_op, open_thread)] = operations
    assert (mkdir_op, open_op) == ("mkdir", "open")
    assert mkdir_thread == open_thread != threading.get_ident()
    assert tool_calls._TOOL_CALL_WRITER._handlers[log_path].delay is True
    assert json.loads(log_path.read_text())["result"] == 0


@pytest.mark.parametrize("operation", ["mkdir", "open", "write"])
def test_tool_call_log_recovers_from_filesystem_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """A single failed record must not prevent later records or leave a flush waiting."""
    paths = test_runtime_paths(tmp_path)
    log_path = tracking_dir(paths) / "tool_calls.jsonl"
    failed = False

    def fail_once() -> None:
        nonlocal failed
        if not failed:
            failed = True
            msg = "Filesystem temporarily unavailable"
            raise OSError(msg)

    mkdir, open_file = Path.mkdir, logging.FileHandler._open

    def maybe_fail_mkdir(path: Path, *args: int, **kwargs: bool) -> None:
        if path == log_path.parent:
            fail_once()
        mkdir(path, *args, **kwargs)

    def maybe_fail_open(handler: logging.FileHandler) -> TextIO:
        if operation == "open":
            fail_once()
        stream = open_file(handler)
        if operation == "write":
            write = stream.write

            def maybe_fail_write(line: str) -> int:
                fail_once()
                return write(line)

            monkeypatch.setattr(stream, "write", maybe_fail_write)
        return stream

    if operation == "mkdir":
        monkeypatch.setattr(Path, "mkdir", maybe_fail_mkdir)
    else:
        monkeypatch.setattr(logging.FileHandler, "_open", maybe_fail_open)
    _record_test_call(paths, 1)
    _record_test_call(paths, 2)
    flush_tool_call_logs()
    assert tool_calls._TOOL_CALL_WRITER._failed_writes == 1
    assert [json.loads(line)["result"] for line in log_path.read_text().splitlines()] == [2]


class _BlockedStderr:
    def __init__(self, release: threading.Event) -> None:
        self._stderr = sys.stderr
        self._release = release

    def write(self, text: str) -> int:
        self._release.wait()
        return self._stderr.write(text)

    def flush(self) -> None:
        self._stderr.flush()


@pytest.mark.parametrize("stderr_mode", ["closed", "blocked"])
def test_tool_call_log_drains_an_inaccessible_path_with_unavailable_stderr(tmp_path: Path, stderr_mode: str) -> None:
    """A failed write must not hold up a healthy write, storage close, or interpreter exit via stderr."""
    child = """
import asyncio
import logging
import sys
from pathlib import Path
from threading import Event

from mindroom.constants import tracking_dir
from mindroom.logging_config import use_library_logging
from mindroom.tool_system.tool_calls import aclose_tool_call_logs
from tests.runtime_fixture_helpers import flush_tool_call_logs, test_runtime_paths
from tests.test_tool_calls import _BlockedStderr, _record_test_call

root = Path(sys.argv[1])
blocked, working = [test_runtime_paths(root / name) for name in ("blocked", "working")]
tracking_dir(blocked).parent.mkdir(parents=True)
tracking_dir(blocked).touch()  # A file in place of the directory always prevents mkdir, even as root.
logging.raiseExceptions = True
if sys.argv[2] == "closed":
    sys.stderr.close()
else:
    sys.stderr = _BlockedStderr(Event())  # Not released, even during atexit.
use_library_logging()
logging.basicConfig(level=logging.WARNING)

_record_test_call(blocked, 0)
_record_test_call(blocked, 1)
_record_test_call(working, 2)
flush_tool_call_logs()
asyncio.run(aclose_tool_call_logs(working.storage_root))
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path), stderr_mode],
        capture_output=True,
        check=False,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    working_log = tmp_path / "working" / "mindroom_data" / "tracking" / "tool_calls.jsonl"
    assert json.loads(working_log.read_text())["result"] == 2


@pytest.mark.parametrize("report_point", ["resume", "flush", "close"])
def test_tool_call_log_overflow_does_not_wait_for_library_stderr(tmp_path: Path, report_point: str) -> None:
    """Overflow notices must not block a resumed producer, flush, or storage close."""
    child = """
import asyncio
import logging
import sys
from pathlib import Path
from threading import Event

from mindroom.logging_config import use_library_logging
from mindroom.tool_system import tool_calls
from tests.runtime_fixture_helpers import flush_tool_call_logs, test_runtime_paths
from tests.test_tool_calls import _BlockedStderr, _ObservedQueue, _record_test_call

paths = test_runtime_paths(Path(sys.argv[1]))
point = sys.argv[2]
writing, write_release = Event(), Event()
use_library_logging()
logging.basicConfig(stream=_BlockedStderr(Event()), level=logging.WARNING)

writer = tool_calls._TOOL_CALL_WRITER
writer._queue = queue = _ObservedQueue()
open_file = tool_calls._RotatingLogFile._open

def stall_open(handler):
    writing.set()
    assert write_release.wait(10)
    return open_file(handler)

tool_calls._RotatingLogFile._open = stall_open
tool_calls._MAX_QUEUED_TOOL_CALL_RECORDS = 1
try:
    _record_test_call(paths, 0)
    assert writing.wait(5)
    queue.idle.clear()
    _record_test_call(paths, 1)  # Overflow while the first record is in flight.
    write_release.set()
    assert queue.idle.wait(5)
    if point == "resume":
        _record_test_call(paths, 2)
    elif point == "close":
        asyncio.run(tool_calls.aclose_tool_call_logs(paths.storage_root))
    flush_tool_call_logs()
    asyncio.run(tool_calls.aclose_tool_call_logs(paths.storage_root))
    assert not writer._handlers
finally:
    write_release.set()
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path), report_point],
        capture_output=True,
        check=False,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    log_path = tmp_path / "mindroom_data" / "tracking" / "tool_calls.jsonl"
    assert [json.loads(line)["result"] for line in log_path.read_text().splitlines()] == (
        [0, 2] if report_point == "resume" else [0]
    )


def test_tool_call_log_drains_at_exit_after_logging_is_reconfigured(tmp_path: Path) -> None:
    """Records accepted after dictConfig must be written even if still queued at exit."""
    child = """
import atexit
import json
import logging.config
import logging.handlers
import sys
import threading
from pathlib import Path

from mindroom.constants import tracking_dir
from mindroom.tool_system.tool_calls import _TOOL_CALL_WRITER
from tests.runtime_fixture_helpers import flush_tool_call_logs, test_runtime_paths
from tests.test_tool_calls import _record_test_call

runtime_paths = test_runtime_paths(Path(sys.argv[1]))
stalled, release = threading.Event(), threading.Event()
emit = logging.handlers.RotatingFileHandler.emit

def stall_after_reconfigure(handler, record):
    if json.loads(record.getMessage())["result"] == 1:
        stalled.set()
        assert release.wait(10)
    emit(handler, record)

logging.handlers.RotatingFileHandler.emit = stall_after_reconfigure
_record_test_call(runtime_paths, 0)
flush_tool_call_logs()
log_path = tracking_dir(runtime_paths) / "tool_calls.jsonl"
stream = _TOOL_CALL_WRITER._handlers[log_path].stream
logging.config.dictConfig({"version": 1})
assert not stream.closed
_record_test_call(runtime_paths, 1)
assert stalled.wait(5), "dictConfig prevented a tool call from reaching the writer"
for index in range(2, 6):
    _record_test_call(runtime_paths, index)
atexit.register(release.set)
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=25,
    )
    assert result.returncode == 0, result.stderr
    log_path = tmp_path / "mindroom_data" / "tracking" / "tool_calls.jsonl"
    assert [json.loads(line)["result"] for line in log_path.read_text().splitlines()] == list(range(6))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork only")
def test_tool_call_log_writer_starts_fresh_after_fork(tmp_path: Path) -> None:
    """A forked child can drain records even though the parent's writer thread does not survive fork."""
    child = """
import os
import signal
import sys
from pathlib import Path

from tests.runtime_fixture_helpers import flush_tool_call_logs, test_runtime_paths
from tests.test_tool_calls import _record_test_call

paths = test_runtime_paths(Path(sys.argv[1]))
_record_test_call(paths, 0)
flush_tool_call_logs()
if (pid := os.fork()) == 0:
    signal.alarm(10)  # Bound a stuck drain or atexit and let the subprocess parent reap this child.
    _record_test_call(paths, 1)
    flush_tool_call_logs()
    sys.exit(0)
_, status = os.waitpid(pid, 0)
assert os.waitstatus_to_exitcode(status) == 0, f"fork child failed with wait status {status}"
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path)],
        capture_output=True,
        check=False,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    log_path = tmp_path / "mindroom_data" / "tracking" / "tool_calls.jsonl"
    assert [json.loads(line)["result"] for line in log_path.read_text().splitlines()] == [0, 1]


def test_tool_call_log_reports_write_failures_to_queued_app_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first write failure is reported promptly to the queued app logs, without spamming further failures."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    child = """
import asyncio
import json
import logging
import sys
from pathlib import Path

from mindroom import logging_config
from mindroom.constants import tracking_dir
from mindroom.tool_system import tool_calls
from mindroom.tool_system.tool_calls import ToolCallTiming, aclose_tool_call_logs, record_tool_failure
from tests.runtime_fixture_helpers import test_runtime_paths

paths = test_runtime_paths(Path(sys.argv[1]))
logging_config.setup_logging(level="WARNING", runtime_paths=paths)
handlers = logging.getLogger().handlers
assert len(handlers) == 2
assert all(isinstance(h, logging_config._QueuedLogHandler) and h.listener is None for h in handlers)
(tracking_dir(paths) / "tool_calls.jsonl").mkdir(parents=True)

def fail_tool_call(index):
    record_tool_failure(
        tool_name="explode", arguments={}, error="boom", timing=ToolCallTiming(result_ready_ms=1),
        agent_name=None, channel=None, room_id=None, thread_id=None, reply_to_event_id=None,
        requester_id=None, session_id=None, correlation_id=f"call-{index}", runtime_paths=paths,
    )

def assert_first_notice_written():
    for handler in handlers:
        handler.flush()
    [notice] = [json.loads(line) for line in logging_config.current_log_file().read_text().splitlines()]
    assert notice["event"] == "Tool call log dropped records due to write errors"
    assert notice["dropped_records"] == 1

fail_tool_call(0)
asyncio.run(aclose_tool_call_logs(paths.storage_root))
assert_first_notice_written()
for index in range(1, 3):
    fail_tool_call(index)
    asyncio.run(aclose_tool_call_logs(paths.storage_root))
assert_first_notice_written()
assert tool_calls._TOOL_CALL_WRITER._failed_writes == 0
assert tool_calls._TOOL_CALL_WRITER._first_write_failure is None
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path)],
        capture_output=True,
        check=False,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    [app_log] = (tmp_path / "mindroom_data" / "logs").glob("*.log")
    for output in (result.stderr, app_log.read_text()):
        [notice] = [json.loads(line) for line in output.splitlines()]
        assert notice["event"] == "Tool call log dropped records due to write errors"
        assert notice["dropped_records"] == 1
        assert notice["first_failed_path"] == str(tmp_path / "mindroom_data" / "tracking" / "tool_calls.jsonl")


def test_record_tool_failure_writes_jsonl_and_rotates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Failure records should append to JSONL and honor rotation limits."""
    runtime_paths = test_runtime_paths(tmp_path)
    log_path = tracking_dir(runtime_paths) / "tool_calls.jsonl"
    backup_path = Path(f"{log_path}.1")

    monkeypatch.setattr(tool_calls, "_TOOL_CALL_LOG_MAX_BYTES", 300)
    monkeypatch.setattr(tool_calls, "_TOOL_CALL_LOG_BACKUPS", 1)

    for index in range(6):
        record_tool_failure(
            tool_name="explode",
            arguments={"payload": "x" * 200, "api_key": "secret"},
            error=RuntimeError(f"boom-{index}"),
            timing=ToolCallTiming(result_ready_ms=10.0 + index),
            agent_name="code",
            room_id="!room:localhost",
            thread_id="$resolved-thread",
            reply_to_event_id="$reply",
            requester_id="@user:localhost",
            session_id="session-1",
            correlation_id=f"corr-{index}",
            channel="matrix",
            runtime_paths=runtime_paths,
        )

    flush_tool_call_logs()
    assert log_path.exists()
    assert backup_path.exists()

    parsed_lines = [
        json.loads(line)
        for path in (backup_path, log_path)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert [line["correlation_id"] for line in parsed_lines] == ["corr-4", "corr-5"]
    assert all(line["tool_name"] == "explode" for line in parsed_lines)


def test_tool_call_records_include_success_and_failure_rows(tmp_path: Path) -> None:
    """Successful and failing tool calls should share the same durable context fields."""
    runtime_paths = test_runtime_paths(tmp_path)
    log_path = tracking_dir(runtime_paths) / "tool_calls.jsonl"

    success_record = record_tool_success(
        tool_name="echo",
        arguments={"api_key": "secret"},
        result={"authorization": "Bearer hidden-token", "ok": True},
        timing=ToolCallTiming(
            before_hooks_ms=1.111,
            tool_body_ms=3.333,
            result_ready_ms=6.666,
        ),
        agent_name="code",
        room_id="!room:localhost",
        thread_id="$resolved-thread",
        reply_to_event_id="$reply",
        requester_id="@user:localhost",
        session_id="session-1",
        correlation_id="corr-shared",
        channel="matrix",
        runtime_paths=runtime_paths,
    )
    failure_record = record_tool_failure(
        tool_name="echo",
        arguments={"api_key": "secret"},
        error=RuntimeError("boom"),
        timing=ToolCallTiming(result_ready_ms=7.0),
        agent_name="code",
        room_id="!room:localhost",
        thread_id="$resolved-thread",
        reply_to_event_id="$reply",
        requester_id="@user:localhost",
        session_id="session-1",
        correlation_id="corr-shared",
        channel="matrix",
        runtime_paths=runtime_paths,
    )

    assert success_record.success is True
    assert success_record.result == {"authorization": "***redacted***", "ok": True}
    assert success_record.reply_to_event_id == "$reply"
    assert success_record.timing == ToolCallTiming(
        before_hooks_ms=1.111,
        tool_body_ms=3.333,
        result_ready_ms=6.666,
    )
    assert failure_record.success is False
    assert failure_record.reply_to_event_id == "$reply"

    flush_tool_call_logs()
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(records) == 2
    assert records[0]["success"] is True
    assert records[0]["reply_to_event_id"] == "$reply"
    assert records[0]["timing"] == {
        "before_hooks_ms": 1.11,
        "result_ready_ms": 6.67,
        "tool_body_ms": 3.33,
    }
    assert records[0]["result"] == {"authorization": "***redacted***", "ok": True}
    assert records[1]["success"] is False
    assert records[1]["reply_to_event_id"] == "$reply"
    assert records[1]["error_type"] == "RuntimeError"
    assert records[1]["timing"] == {"result_ready_ms": 7.0}
    assert (records[0]["duration_ms"], records[1]["duration_ms"]) == (6.67, 7.0)
    for key in ("agent_name", "channel", "room_id", "thread_id", "requester_id", "session_id", "correlation_id"):
        assert records[0][key] == records[1][key]


def test_tool_call_records_omit_unmeasured_phases(tmp_path: Path) -> None:
    """A call measured only to its result records its ready time, which is its duration, and no other phase."""
    runtime_paths = test_runtime_paths(tmp_path)
    log_path = tracking_dir(runtime_paths) / "tool_calls.jsonl"

    success_record = record_tool_success(
        tool_name="echo",
        arguments={},
        result="ok",
        timing=ToolCallTiming(result_ready_ms=1.0),
        agent_name="code",
        channel="matrix",
        room_id="!room:localhost",
        thread_id="$resolved-thread",
        reply_to_event_id="$reply-success",
        requester_id="@user:localhost",
        session_id="session-1",
        correlation_id="corr-ready-only",
        runtime_paths=runtime_paths,
    )
    failure_record = record_tool_failure(
        tool_name="explode",
        arguments={},
        error=RuntimeError("boom"),
        timing=ToolCallTiming(result_ready_ms=2.0),
        agent_name="code",
        channel="matrix",
        room_id="!room:localhost",
        thread_id="$resolved-thread",
        reply_to_event_id="$reply-failure",
        requester_id="@user:localhost",
        session_id="session-1",
        correlation_id="corr-ready-only",
        runtime_paths=runtime_paths,
    )

    assert success_record.as_dict()["timing"] == {"result_ready_ms": 1.0}
    assert failure_record.as_dict()["timing"] == {"result_ready_ms": 2.0}
    flush_tool_call_logs()
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert [(record["duration_ms"], record["timing"]) for record in records] == [
        (1.0, {"result_ready_ms": 1.0}),
        (2.0, {"result_ready_ms": 2.0}),
    ]


def test_record_tool_failure_logs_secondary_write_errors(tmp_path: Path) -> None:
    """A synchronous append error leaves the original record intact but logs neither exception's text or chain."""
    runtime_paths = test_runtime_paths(tmp_path)
    detail = "synthetic tool failure"

    with (
        patch(
            "mindroom.tool_system.tool_calls._append_tool_call_record",
            side_effect=OSError("synthetic write failure"),
        ) as append,
        capture_logs() as logs,
    ):
        # The tool hook records raised failures from inside its exception handler.
        try:
            raise RuntimeError(detail)  # noqa: TRY301 - the append must run with an active tool exception
        except RuntimeError as error:
            record = record_tool_failure(
                tool_name="explode",
                arguments={},
                error=error,
                timing=ToolCallTiming(result_ready_ms=10.0),
                agent_name="code",
                room_id="!room:localhost",
                thread_id="$resolved-thread",
                reply_to_event_id="$reply",
                requester_id="@user:localhost",
                session_id="session-1",
                correlation_id="corr-write-fail",
                channel="matrix",
                runtime_paths=runtime_paths,
            )

    append.assert_called_once_with(record, runtime_paths)
    assert record.tool_name == "explode"
    assert record.error_type == "RuntimeError"
    assert record.error_message == detail
    [entry] = [log for log in logs if log["event"] == "Failed to persist tool failure record"]
    assert entry["log_level"] == "error"
    assert entry["tool_name"] == "explode"
    assert entry["correlation_id"] == "corr-write-fail"
    assert not entry.get("exc_info")
    assert entry["error_type"] == "OSError"
    assert "synthetic" not in str(entry)


def test_record_tool_failure_skips_persistence_without_runtime_paths() -> None:
    """The durable record should still be built when runtime paths are unavailable."""
    with patch("mindroom.tool_system.tool_calls._append_tool_call_record") as mock_append:
        record = record_tool_failure(
            tool_name="explode",
            arguments={"api_key": "secret"},
            error=RuntimeError("boom"),
            timing=ToolCallTiming(result_ready_ms=10.0),
            agent_name="code",
            room_id="!room:localhost",
            thread_id="$resolved-thread",
            reply_to_event_id="$reply",
            requester_id="@user:localhost",
            session_id="session-1",
            correlation_id="corr-no-runtime",
            channel="matrix",
            runtime_paths=None,
        )

    assert record.tool_name == "explode"
    assert record.arguments == {"api_key": "***redacted***"}
    mock_append.assert_not_called()


def test_record_tool_success_redacts_large_result_payloads() -> None:
    """Success records should reuse the same sanitizer as failure records."""
    record = record_tool_success(
        tool_name="demo",
        arguments={"api_key": "secret"},
        result={
            "authorization": "Bearer hidden-token",
            "payload": "x" * 5000,
        },
        timing=ToolCallTiming(result_ready_ms=5.0),
        agent_name="code",
        channel="matrix",
        room_id="!room:localhost",
        thread_id="$resolved-thread",
        reply_to_event_id="$reply",
        requester_id="@user:localhost",
        session_id="session-1",
        correlation_id="corr-success",
        runtime_paths=None,
    )

    assert record.success is True
    assert record.arguments == {"api_key": "***redacted***"}
    assert record.result == {
        "authorization": "***redacted***",
        "payload": ("x" * (tool_calls._MAX_STRING_LENGTH - len("... [truncated]"))) + "... [truncated]",
    }


def test_record_tool_failure_uses_redaction_markers_and_truncates_large_payloads() -> None:
    """Large values should stay bounded while preserving explicit redaction markers."""
    record = record_tool_failure(
        tool_name="demo",
        arguments={
            "api_key": "secret",
            "payload": "x" * 5000,
            "items": [str(index) for index in range(30)],
        },
        error=RuntimeError("cookie=session-secret"),
        timing=ToolCallTiming(result_ready_ms=5.0),
        agent_name="code",
        channel="matrix",
        room_id="!room:localhost",
        thread_id="$resolved-thread",
        reply_to_event_id="$reply",
        requester_id="@user:localhost",
        session_id="session-1",
        correlation_id="corr-3",
        runtime_paths=None,
    )

    assert record.arguments["api_key"] == "***redacted***"
    assert record.arguments["payload"].endswith("... [truncated]")
    assert len(record.arguments["payload"]) == tool_calls._MAX_STRING_LENGTH
    assert record.arguments["items"][-1] == "... [truncated]"
    assert record.error_message == "cookie=***redacted***"


def test_sanitize_failure_value_truncates_at_max_redaction_depth() -> None:
    """Nested values beyond the configured redaction depth should be truncated."""
    assert tool_calls.sanitize_failure_value(
        {"a": {"b": {"c": {"d": {"e": {"f": {"g": "secret"}}}}}}},
    ) == {
        "a": {
            "b": {
                "c": {
                    "d": {
                        "e": {
                            "f": tool_calls._TRUNCATED,
                        },
                    },
                },
            },
        },
    }
