"""Tests for structured logging configuration."""

from __future__ import annotations

import asyncio
import copy
import io
import json
import logging
import logging.config
import os
import pickle
import socket
import subprocess
import sys
import threading
import time
import warnings
from typing import TYPE_CHECKING, NoReturn, cast

import aiohttp
import httpx
import httpx2
import nio
import pytest
import requests
import structlog
import urllib3
import uvicorn
from anthropic import Anthropic
from fastapi import FastAPI, WebSocket
from fastapi.responses import RedirectResponse
from mem0 import AsyncMemory
from uvicorn.logging import AccessFormatter

from mindroom import logging_config
from mindroom.constants import RuntimePaths
from mindroom.logging_config import (
    bound_log_context,
    configure_default_logging,
    current_log_file,
    get_logger,
    setup_logging,
    setup_subprocess_logging,
    subprocess_logging_env,
    text_shape,
)
from mindroom.message_target import MessageTarget
from mindroom.redaction import REDACTED
from tests.support.common import SETTLE_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path
    from typing import TextIO


@pytest.mark.parametrize(("text", "lines"), [("", 0), ("abc", 1), ("\n", 2), ("a\r\nb\n", 3), ("a\rb", 1)])
def test_text_shape_line_convention(text: str, lines: int) -> None:
    """Empty input has no lines, and LF counts even when trailing or part of CRLF."""
    assert text_shape(text) == {"chars": len(text), "lines": lines, "triple_backticks": 0, "ascii": True}


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    return RuntimePaths(
        config_path=config_path,
        config_dir=tmp_path,
        env_path=tmp_path / ".env",
        storage_root=tmp_path / "mindroom_data",
    )


def _last_stderr_line(capsys: pytest.CaptureFixture[str]) -> str:
    return capsys.readouterr().err.strip().splitlines()[-1]


def _last_stderr_payload(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    return json.loads(_last_stderr_line(capsys))


def _raise_value_error() -> NoReturn:
    msg = "boom"
    raise ValueError(msg)


def _raise_secret_value_error() -> NoReturn:
    msg = "api_key=api-secret"
    raise ValueError(msg)


# No redaction rule recognizes this value, so only omitting frame locals keeps it out of logs.
_FRAME_LOCAL_CREDENTIAL = "frame-local-credential"


def _raise_with_credential_in_frame(extra_header: str) -> NoReturn:
    git_env = {"GIT_CONFIG_VALUE_0": extra_header}
    msg = f"git failed with {', '.join(git_env)} configured"
    raise ValueError(msg)


def test_setup_logging_json_mode_emits_expected_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """JSON mode should emit the expected structured fields for structlog loggers."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    get_logger("tests.logging").info("test_event", room_id="!room:example.org")

    payload = _last_stderr_payload(capsys)

    assert payload["event"] == "test_event"
    assert payload["level"] == "info"
    assert payload["logger"] == "tests.logging"
    assert payload["room_id"] == "!room:example.org"
    assert "timestamp" in payload


def test_setup_logging_json_mode_redacts_sensitive_structured_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Structured log output should retain audit fields while redacting bearer material."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    get_logger("tests.logging").info(
        "request_audit",
        headers={
            "Authorization": "Bearer auth-secret",
            "set-cookie": "session=secret",
        },
        payload={
            "nested": [
                {"access_token": "access-secret"},
                {"clientSecret": "client-secret"},
            ],
        },
        callback_url="https://example.test/oauth/callback?code=code-secret&state=state-secret&keep=1",
    )

    payload = _last_stderr_payload(capsys)

    assert payload["event"] == "request_audit"
    assert payload["headers"] == {
        "Authorization": "***redacted***",
        "set-cookie": "***redacted***",
    }
    assert payload["payload"] == {
        "nested": [
            {"access_token": "***redacted***"},
            {"clientSecret": "***redacted***"},
        ],
    }
    assert payload["callback_url"] == (
        "https://example.test/oauth/callback?code=***redacted***&state=***redacted***&keep=1"
    )


def test_setup_logging_json_mode_redacts_foreign_logger_extra_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Foreign stdlib log records should pass through the same redaction processor."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    logging.getLogger("test.foreign").info(
        "foreign audit",
        extra={"headers": {"authorization": "Bearer auth-secret"}, "api_key": "api-secret"},
    )

    payload = _last_stderr_payload(capsys)

    assert payload["event"] == "foreign audit"
    assert payload["headers"] == {"authorization": "***redacted***"}
    assert payload["api_key"] == "***redacted***"


def test_bound_log_context_from_message_target_binds_and_restores_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Scoped log context should include target fields only within the active scope."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    target = MessageTarget.resolve(
        room_id="!room:example.org",
        thread_id="$thread",
        reply_to_event_id="$reply",
    )

    with bound_log_context(**target.log_context):
        get_logger("tests.logging").info("scoped_event")
    get_logger("tests.logging").info("outside_scope")

    lines = capsys.readouterr().err.strip().splitlines()
    scoped_payload = json.loads(lines[0])
    outside_payload = json.loads(lines[1])

    assert scoped_payload["event"] == "scoped_event"
    assert scoped_payload["room_id"] == "!room:example.org"
    assert scoped_payload["thread_id"] == "$thread"
    assert outside_payload["event"] == "outside_scope"
    assert "room_id" not in outside_payload
    assert "thread_id" not in outside_payload


def test_setup_logging_json_mode_includes_logger_for_foreign_logger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """JSON mode should add the stdlib logger name for foreign log records."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    logging.getLogger("test.foreign").info("foreign message")

    payload = _last_stderr_payload(capsys)

    assert payload["event"] == "foreign message"
    assert payload["level"] == "info"
    assert payload["logger"] == "test.foreign"
    assert "timestamp" in payload


def test_setup_logging_drops_mem0_advice_to_leave_chroma_and_keeps_other_mem0_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Mem0 advises leaving Chroma each time a memory is built, which MindRoom does per memory operation."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    AsyncMemory.from_config(
        {
            "embedder": {"provider": "openai", "config": {"api_key": "sk-test"}},
            "llm": {"provider": "openai", "config": {"api_key": "sk-test"}},
            "vector_store": {"provider": "chroma", "config": {"collection_name": "memories", "path": str(tmp_path)}},
            "history_db_path": str(tmp_path / "history.db"),
        },
    )
    logging.getLogger("mem0.memory.main").warning("Another Mem0 warning")

    events = [json.loads(line)["event"] for line in capsys.readouterr().err.strip().splitlines()]
    assert "Another Mem0 warning" in events
    assert not [event for event in events if "keyword search" in event]


def test_setup_logging_logger_level_overrides_allow_selective_debug(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Logger overrides should allow MindRoom debug logs without enabling every library."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    monkeypatch.setenv("MINDROOM_LOGGER_LEVELS", "mindroom:DEBUG,httpx:WARNING")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    get_logger("mindroom.test").debug("mindroom_debug_visible")
    logging.getLogger("httpx").info("httpx_info_hidden")

    lines = capsys.readouterr().err.strip().splitlines()

    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "mindroom_debug_visible"
    assert payload["level"] == "debug"
    assert payload["logger"] == "mindroom.test"


def test_setup_logging_logger_level_overrides_accept_whitespace_and_semicolons(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Operators can use comma or semicolon separated logger override lists."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    monkeypatch.setenv("MINDROOM_LOGGER_LEVELS", " mindroom : DEBUG ; anthropic : ERROR ")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    logging.getLogger("anthropic").warning("anthropic_warning_hidden")
    logging.getLogger("mindroom.example").debug("mindroom_debug_visible")

    payload = _last_stderr_payload(capsys)

    assert payload["event"] == "mindroom_debug_visible"
    assert payload["logger"] == "mindroom.example"


def test_setup_logging_defaults_quiet_noisy_nio_crypto_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Default logger levels should quiet noisy Matrix crypto warning bursts only."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    monkeypatch.delenv("MINDROOM_LOGGER_LEVELS", raising=False)
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    logging.getLogger("nio.crypto.log").warning("Error decrypting megolm event, no session found")
    get_logger("mindroom.delivery").warning("delivery_error_visible")

    lines = capsys.readouterr().err.strip().splitlines()

    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "delivery_error_visible"
    assert payload["logger"] == "mindroom.delivery"


def test_setup_logging_allows_explicit_nio_crypto_warning_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Operators should be able to re-enable Matrix crypto warnings for diagnostics."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    monkeypatch.setenv("MINDROOM_LOGGER_LEVELS", "nio.crypto:WARNING")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    logging.getLogger("nio.crypto.log").warning("Error decrypting megolm event, no session found")

    payload = _last_stderr_payload(capsys)

    assert payload["event"] == "Error decrypting megolm event, no session found"
    assert payload["level"] == "warning"
    assert payload["logger"] == "nio.crypto.log"


def test_setup_logging_json_mode_foreign_logger_inherits_bound_log_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Foreign loggers should include active structured room/thread context."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    with bound_log_context(room_id="!room:example.org", thread_id="$thread:example.org"):
        logging.getLogger("test.foreign").info("foreign scoped message")

    payload = _last_stderr_payload(capsys)

    assert payload["event"] == "foreign scoped message"
    assert payload["logger"] == "test.foreign"
    assert payload["room_id"] == "!room:example.org"
    assert payload["thread_id"] == "$thread:example.org"


@pytest.mark.parametrize("log_format", ["json", "text"])
@pytest.mark.parametrize("foreign_logger", [False, True])
@pytest.mark.asyncio
async def test_logging_preserves_nio_errors_with_real_transport_and_redacts_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    log_format: str,
    foreign_logger: bool,
) -> None:
    """Live transport objects must not erase diagnostics or leak their credentials."""

    async def respond(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        body = json.dumps(
            {"errcode": "M_FORBIDDEN", "error": "synthetic denial; api_key=synthetic-message-secret"},
        ).encode()
        writer.write(
            b"HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\n"
            b"Set-Cookie: session=synthetic-transport-secret\r\n"
            b"Content-Length: " + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body,
        )
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    monkeypatch.setenv("MINDROOM_LOG_FORMAT", log_format)
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()
    server = await asyncio.start_server(respond, "127.0.0.1", 0)
    async with server, aiohttp.ClientSession() as session:
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/synthetic"
        async with session.get(url, headers={"Authorization": "Bearer synthetic-request-secret"}) as transport:
            response = nio.RoomSendError.from_dict(await transport.json(), room_id="!room:example.test")
            response.transport_response = transport
            logger_name = "tests.logging.transport"
            if foreign_logger:
                logging.getLogger(logger_name).warning("matrix_operation_failed", extra={"response": response})
            else:
                get_logger(logger_name).warning("matrix_operation_failed", response=response)

    output = capsys.readouterr().err
    assert "matrix_operation_failed" in output
    assert logger_name in output
    assert "warning" in output
    assert "M_FORBIDDEN" in output
    assert "synthetic denial" in output
    assert "[redaction failed]" not in output
    for secret in ("synthetic-message-secret", "synthetic-transport-secret", "synthetic-request-secret"):
        assert secret not in output
    if log_format == "json":
        payload = json.loads(output.strip().splitlines()[-1])
        assert payload["event"] == "matrix_operation_failed"
        assert payload["level"] == "warning"
        assert payload["logger"] == logger_name
        assert payload["response"]["status_code"] == "M_FORBIDDEN"
        assert payload["response"]["message"] == "synthetic denial; api_key=***redacted***"
    assert response.transport_response is transport


def test_setup_logging_text_mode_does_not_emit_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Text mode should keep the default console renderer instead of emitting JSON."""
    monkeypatch.delenv("MINDROOM_LOG_FORMAT", raising=False)
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    get_logger("tests.logging").info("text_mode_event", room_id="!room:example.org")

    line = _last_stderr_line(capsys)

    assert "text_mode_event" in line
    with pytest.raises(json.JSONDecodeError):
        json.loads(line)


@pytest.mark.parametrize(
    ("is_terminal", "no_color", "console_colors"),
    [(False, None, False), (True, None, True), (True, "", True), (True, "1", False)],
)
def test_log_colors_follow_output_and_no_color_without_coloring_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    is_terminal: bool,
    no_color: str | None,
    console_colors: bool,
) -> None:
    """Only interactive output without NO_COLOR may contain terminal styling."""
    monkeypatch.delenv("MINDROOM_LOG_FORMAT", raising=False)
    if no_color is None:
        monkeypatch.delenv("NO_COLOR", raising=False)
    else:
        monkeypatch.setenv("NO_COLOR", no_color)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: is_terminal)
    runtime_paths = _runtime_paths(tmp_path)
    setup_logging(runtime_paths=runtime_paths)
    capsys.readouterr()

    get_logger("tests.logging").info("structured_event", sample_count=12)
    logging.getLogger("nio.client.async_client").warning("Timed out, sleeping for 60s")
    try:
        _raise_value_error()
    except ValueError:
        get_logger("tests.logging").exception("exception_event")

    console = capsys.readouterr().err
    logging.shutdown()
    saved = next((runtime_paths.storage_root / "logs").glob("mindroom_*.log")).read_text()
    for output in (console, saved):
        assert "structured_event" in output
        assert "Timed out, sleeping for 60s" in output
        assert "ValueError" in output
        assert "boom" in output
    assert ("\x1b[" in console) is console_colors
    assert "\x1b" not in saved


@pytest.mark.parametrize("is_terminal", [False, True])
def test_setup_logging_text_mode_redacts_exception_tracebacks_without_pretty_exception_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    is_terminal: bool,
) -> None:
    """Text tracebacks suit their output stream without leaking exception secrets."""
    monkeypatch.delenv("MINDROOM_LOG_FORMAT", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: is_terminal)
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            _raise_secret_value_error()
        except ValueError:
            get_logger("tests.logging").exception(
                "test_exception",
                authorization="Bearer auth-secret",
            )

    output = capsys.readouterr().err

    assert not any("format_exc_info" in str(warning.message) for warning in caught)
    assert "ValueError" in output
    assert "api-secret" not in output
    assert "auth-secret" not in output
    assert "***redacted***" in output
    assert ("\x1b[" in output) is is_terminal
    if not is_terminal:
        assert "Traceback (most recent call last):" in output


def test_setup_logging_json_mode_renders_exception_field_for_exc_info_true(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """JSON mode should render exc_info=True into an exception field."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    try:
        _raise_value_error()
    except ValueError:
        get_logger("tests.logging").exception("test_exception", agent="alpha")

    payload = _last_stderr_payload(capsys)

    assert payload["event"] == "test_exception"
    assert payload["agent"] == "alpha"
    assert isinstance(payload["exception"], str)
    assert "ValueError: boom" in payload["exception"]


def test_setup_logging_json_mode_renders_exception_field_for_exception_instance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """JSON mode should render exception instances passed via exc_info."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    get_logger("tests.logging").error("test_exception_instance", exc_info=ValueError("boom"))

    payload = _last_stderr_payload(capsys)

    assert payload["event"] == "test_exception_instance"
    assert isinstance(payload["exception"], str)
    assert "ValueError: boom" in payload["exception"]


def test_setup_logging_json_mode_renders_exception_field_for_exc_info_tuple(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """JSON mode should render exc_info tuples into an exception field."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    try:
        _raise_value_error()
    except ValueError:
        get_logger("tests.logging").error("test_exception_tuple", exc_info=sys.exc_info())

    payload = _last_stderr_payload(capsys)

    assert payload["event"] == "test_exception_tuple"
    assert isinstance(payload["exception"], str)
    assert "ValueError: boom" in payload["exception"]


@pytest.mark.parametrize(
    ("renderer", "is_terminal"),
    [("json", False), ("text", False), ("text", True), ("default", False)],
    ids=["json", "text", "colored", "default"],
)
def test_logged_tracebacks_omit_frame_locals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    renderer: str,
    is_terminal: bool,
) -> None:
    """Every renderer keeps the traceback without printing the locals of its frames."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", renderer)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: is_terminal)
    if renderer == "default":
        configure_default_logging()
    else:
        setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    capsys.readouterr()

    try:
        _raise_with_credential_in_frame(_FRAME_LOCAL_CREDENTIAL)
    except ValueError:
        get_logger("tests.logging").exception("test_exception")

    captured = capsys.readouterr()
    output = captured.out if renderer == "default" else captured.err

    assert "_raise_with_credential_in_frame" in output
    assert "git failed with GIT_CONFIG_VALUE_0 configured" in output
    assert _FRAME_LOCAL_CREDENTIAL not in output


@pytest.mark.parametrize(
    "wrapper_class",
    [structlog.stdlib.BoundLogger, structlog.BoundLogger],
    ids=["stdlib-wrapper", "generic-wrapper"],
)
def test_logs_an_exceptions_traceback_once_through_stdlib_loggers(
    capsys: pytest.CaptureFixture[str],
    wrapper_class: type[structlog.BoundLoggerBase],
) -> None:
    """A program that hands MindRoom's records to stdlib loggers gets each traceback once."""
    configure_default_logging()
    logging.getLogger().addHandler(logging.StreamHandler(sys.stderr))
    structlog.configure(wrapper_class=wrapper_class, logger_factory=structlog.stdlib.LoggerFactory())

    try:
        _raise_secret_value_error()
    except ValueError:
        get_logger("tests.logging").exception("test_exception")

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert output.count("Traceback (most recent call last):") == 1
    assert "_raise_secret_value_error" in output
    assert "api-secret" not in output


@pytest.mark.parametrize(
    "structlog_setup",
    [
        pytest.param(structlog.reset_defaults, id="structlog-defaults"),
        pytest.param(lambda: structlog.configure(wrapper_class=structlog.stdlib.BoundLogger), id="stdlib-wrapper"),
        pytest.param(lambda: structlog.configure(wrapper_class=structlog.BoundLogger), id="generic-wrapper"),
        pytest.param(
            lambda: structlog.configure(
                wrapper_class=structlog.stdlib.BoundLogger,
                logger_factory=lambda *args: logging.LoggerAdapter(logging.getLogger(*args)),
            ),
            id="logger-adapter",
        ),
        pytest.param(
            lambda: structlog.configure(
                processors=[structlog.processors.dict_tracebacks, structlog.processors.JSONRenderer()],
            ),
            id="own-processors",
        ),
    ],
)
def test_library_logging_keeps_mindroom_records_redacted_whatever_structlog_does(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    structlog_setup: Callable[[], None],
) -> None:
    """A program's structlog setup neither undoes the redaction of MindRoom's records nor adds a raw traceback."""
    monkeypatch.setattr(logging_config, "_library_logging", False)
    logging_config.use_library_logging()
    structlog_setup()
    logging.getLogger().addHandler(logging.StreamHandler(sys.stderr))

    try:
        _raise_with_credential_in_frame(_FRAME_LOCAL_CREDENTIAL)
    except ValueError:
        get_logger("tests.library").exception("test_exception", api_key="api-secret")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("Traceback (most recent call last):") == 1
    assert "git failed with GIT_CONFIG_VALUE_0 configured" in captured.err
    assert _FRAME_LOCAL_CREDENTIAL not in captured.err
    assert "api-secret" not in captured.err


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        (logging.DEBUG, ["mindroom_debug", "mindroom_info", "mindroom_warning"]),
        (logging.WARNING, ["mindroom_warning"]),
    ],
)
def test_library_logging_follows_the_programs_logging_level(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    level: int,
    expected: list[str],
) -> None:
    """MindRoom's records, `%`-style arguments filled in, reach the program's own handlers at its root level."""
    monkeypatch.setattr(logging_config, "_library_logging", False)
    logging_config.use_library_logging()
    logging.getLogger().addHandler(logging.StreamHandler(sys.stderr))
    logging.getLogger().setLevel(level)

    for method in ("debug", "info", "warning"):
        getattr(get_logger("tests.library"), method)("mindroom_%s", method)

    captured = capsys.readouterr()
    assert captured.out == ""
    events = ["mindroom_debug", "mindroom_info", "mindroom_warning"]
    assert [event for event in events if event in captured.err] == expected


def test_a_logger_survives_pickling_and_copying() -> None:
    """A logger pickles and copies, as structlog's own loggers do."""
    logger = get_logger("tests.library")

    for clone in (pickle.loads(pickle.dumps(logger)), copy.copy(logger), copy.deepcopy(logger)):  # noqa: S301
        clone.info("copied")


def test_library_logging_renders_no_record_below_the_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """A debug record that nothing shows, such as one holding a full prompt, is never rendered or redacted."""
    monkeypatch.setattr(logging_config, "_library_logging", False)
    logging_config.use_library_logging()
    rendered: list[str] = []

    class _Prompt:
        def __repr__(self) -> str:
            rendered.append("prompt")
            return "prompt"

    get_logger("tests.library").debug("Prepared agent full prompt", full_prompt=_Prompt())

    assert rendered == []


def test_knowledge_refresh_subprocess_failure_omits_frame_locals() -> None:
    """The refresh child's failure traceback omits frame locals, and the failure it reports carries none either."""
    request = {"base_id": "docs", "config_data": {"GIT_CONFIG_VALUE_0": _FRAME_LOCAL_CREDENTIAL}}

    completed = subprocess.run(
        [sys.executable, "-m", "mindroom.knowledge.refresh_entrypoint"],
        input=json.dumps(request).encode(),
        capture_output=True,
        check=False,
        timeout=60,
    )

    stderr = completed.stderr.decode()
    assert completed.returncode == 0
    assert json.loads(completed.stdout)["error"] == "Knowledge refresh subprocess request is missing config_path"
    assert "Knowledge refresh subprocess failed" in stderr
    assert _FRAME_LOCAL_CREDENTIAL not in stderr
    assert "Traceback (most recent call last):" in stderr
    assert "_load_subprocess_refresh_request" in stderr
    assert "missing config_path" in stderr


def _stderr_records(stderr: bytes) -> list[dict[str, object]]:
    return [json.loads(line) for line in stderr.decode().splitlines()]


def test_subprocess_logging_matches_parent_format_and_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child configured from the parent's env logs JSON to stderr at the parent's level."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="WARNING", runtime_paths=_runtime_paths(tmp_path))
    child = """
import logging
from mindroom.logging_config import get_logger, setup_subprocess_logging

setup_subprocess_logging()
logger = get_logger("tests.child")
logger.debug("child_debug")
logger.info("child_info")
logger.warning("child_warning")
stdlib_logger = logging.getLogger("tests.stdlib")
stdlib_logger.info("Found 3 documents")
stdlib_logger.warning("Skipping a knowledge file above the read cap")
"""

    completed = subprocess.run(
        [sys.executable, "-c", child],
        env={**os.environ, **subprocess_logging_env()},
        capture_output=True,
        check=True,
        timeout=60,
    )

    assert completed.stdout == b""
    records = _stderr_records(completed.stderr)
    assert [(record["event"], record["level"], record["logger"]) for record in records] == [
        ("child_warning", "warning", "tests.child"),
        ("Skipping a knowledge file above the read cap", "warning", "tests.stdlib"),
    ]
    assert all("timestamp" in record for record in records)


def test_knowledge_refresh_subprocess_logs_like_its_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refresh child entrypoint logs like its parent, keeping stdout for the result it reports."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))

    completed = subprocess.run(
        [sys.executable, "-m", "mindroom.knowledge.refresh_entrypoint"],
        input=json.dumps({"base_id": "docs"}).encode(),
        env={**os.environ, **subprocess_logging_env()},
        capture_output=True,
        check=False,
        timeout=60,
    )

    assert completed.returncode == 0
    assert json.loads(completed.stdout)["error"] == "Knowledge refresh subprocess request is missing config_data"
    failed, finished = _stderr_records(completed.stderr)
    assert failed["event"] == "Knowledge refresh subprocess failed"
    assert failed["level"] == "error"
    assert "missing config_data" in str(failed["exception"])
    assert (finished["event"], finished["level"]) == ("Knowledge refresh subprocess completed", "info")


def test_subprocess_logging_appends_to_the_parent_log_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child given the parent's log file appends its records there, next to the parent's."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    log_file = current_log_file()
    assert log_file is not None
    assert log_file.parent.name == "logs"
    get_logger("tests.parent").info("parent_event")

    setup_subprocess_logging(log_file=log_file)
    get_logger("tests.child").info("child_event")
    logging.shutdown()

    events = [json.loads(line)["event"] for line in log_file.read_text().splitlines()]
    assert "parent_event" in events
    assert events[-1] == "child_event"


class _StallingLogStream:
    """A log stream whose writes wait while `writable` is clear, like a network file system or stderr reader that stalls."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self.writable = threading.Event()
        self.writable.set()
        self.stalled = threading.Event()

    def write(self, text: str) -> int:
        if not self.writable.is_set():
            self.stalled.set()
            self.writable.wait()
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()

    def close(self) -> None:
        self._stream.close()

    def isatty(self) -> bool:
        return False

    def getvalue(self) -> str:
        return cast("io.StringIO", self._stream).getvalue()


@pytest.fixture
def stalling_log_files(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[_StallingLogStream]]:
    """Open log files behind streams the test can stall, and free any stall the test leaves behind."""
    streams: list[_StallingLogStream] = []
    open_file = logging.FileHandler._open

    def open_stalling(handler: logging.FileHandler) -> _StallingLogStream:
        stream = _StallingLogStream(open_file(handler))
        streams.append(stream)
        return stream

    monkeypatch.setattr(logging.FileHandler, "_open", open_stalling)
    yield streams
    for stream in streams:
        stream.writable.set()


def _wait_for_log_lines(log_file: Path, count: int) -> None:
    deadline = time.monotonic() + SETTLE_TIMEOUT_SECONDS
    while len(log_file.read_text().splitlines()) < count:
        assert time.monotonic() < deadline, f"log file never reached {count} lines"
        time.sleep(0.01)


@pytest.mark.asyncio
async def test_stalled_log_file_write_leaves_the_event_loop_and_stderr_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stalling_log_files: list[_StallingLogStream],
) -> None:
    """A log file write that hangs neither blocks the event loop nor delays stderr, and the file catches up in order."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    log_file = current_log_file()
    assert log_file is not None
    [log_stream] = stalling_log_files
    log_stream.writable.clear()
    # A write on the logging thread would hold the loop until this timer frees it.
    unstall = threading.Timer(10, log_stream.writable.set)
    unstall.start()
    try:
        started = time.monotonic()
        for index in range(3):
            get_logger("tests.logging").info("logged_during_stall", index=index)
            await asyncio.sleep(0)
        loop_lag = time.monotonic() - started
        assert loop_lag < 1
        assert log_stream.stalled.wait(SETTLE_TIMEOUT_SECONDS)
        assert not log_stream.writable.is_set()
        console = capsys.readouterr().err
    finally:
        unstall.cancel()
        log_stream.writable.set()
    logging.shutdown()

    records = [json.loads(line) for line in console.splitlines()]
    assert [(record["event"], record.get("index")) for record in records] == [
        ("Logging initialized", None),
        ("logged_during_stall", 0),
        ("logged_during_stall", 1),
        ("logged_during_stall", 2),
    ]
    assert log_file.read_text() == console


def test_stalled_log_file_notes_the_records_it_dropped_past_its_queue_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stalling_log_files: list[_StallingLogStream],
) -> None:
    """From the queue limit until the writer catches up, records skip the file; a note then says how many."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    log_file = current_log_file()
    assert log_file is not None
    [log_stream] = stalling_log_files
    logger = get_logger("tests.logging")

    def log_during_stall(first_index: int) -> None:
        """Log seven records: one stalls in the write, two fill the queue, and four are dropped."""
        monkeypatch.setattr(logging_config, "_MAX_QUEUED_LOG_RECORDS", 2)
        log_stream.writable.clear()
        log_stream.stalled.clear()
        try:
            logger.info("logged_during_stall", index=first_index)
            assert log_stream.stalled.wait(SETTLE_TIMEOUT_SECONDS)
            for index in range(first_index + 1, first_index + 6):
                logger.info("logged_during_stall", index=index)
            # Room below the cap does not resume the file until the writer has caught up.
            monkeypatch.setattr(logging_config, "_MAX_QUEUED_LOG_RECORDS", 10)
            logger.info("logged_during_stall", index=first_index + 6)
        finally:
            log_stream.writable.set()

    _wait_for_log_lines(log_file, 1)
    log_during_stall(0)
    _wait_for_log_lines(log_file, 4)
    with bound_log_context(room_id="!room:example.org"):
        logger.info("logged_after_stall")
    _wait_for_log_lines(log_file, 6)
    log_during_stall(7)
    logging.shutdown()

    records = [json.loads(line) for line in log_file.read_text().splitlines()]
    note = ("Log output dropped records while its writes were stalled", None, 4)
    assert [(record["event"], record.get("index"), record.get("dropped_records")) for record in records] == [
        ("Logging initialized", None, None),
        ("logged_during_stall", 0, None),
        ("logged_during_stall", 1, None),
        ("logged_during_stall", 2, None),
        note,
        ("logged_after_stall", None, None),
        ("logged_during_stall", 7, None),
        ("logged_during_stall", 8, None),
        ("logged_during_stall", 9, None),
        note,
    ]
    assert records[5]["room_id"] == "!room:example.org"
    assert {
        (record["logger"], record["level"], record["log_output"], "room_id" in record)
        for record in (records[4], records[9])
    } == {("mindroom.logging_config", "warning", "log file", False)}


def _wait_for_stream_lines(stream: _StallingLogStream, count: int) -> None:
    deadline = time.monotonic() + SETTLE_TIMEOUT_SECONDS
    while len(stream.getvalue().splitlines()) < count:
        assert time.monotonic() < deadline, f"stream never reached {count} lines"
        time.sleep(0.01)


@pytest.mark.asyncio
async def test_stalled_stderr_leaves_the_event_loop_running_and_notes_the_records_it_dropped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stderr write that hangs, as behind a slow log reader, blocks neither the loop nor the file, and stderr catches up.

    From the queue limit until the writer has caught up, records skip stderr only, and a note there says how many.
    """
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    stderr = _StallingLogStream(io.StringIO())
    monkeypatch.setattr(sys, "stderr", stderr)
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    log_file = current_log_file()
    assert log_file is not None
    _wait_for_stream_lines(stderr, 1)
    monkeypatch.setattr(logging_config, "_MAX_QUEUED_LOG_RECORDS", 3)
    logger = get_logger("tests.logging")
    stderr.writable.clear()
    # A write on the logging thread would hold the loop until this timer frees it.
    unstall = threading.Timer(10, stderr.writable.set)
    unstall.start()
    try:
        started = time.monotonic()
        for index in range(8):
            logger.info("logged_during_stall", index=index)
            if index == 0:
                assert stderr.stalled.wait(SETTLE_TIMEOUT_SECONDS)
            # One record at a time keeps the file's own queue below the limit.
            _wait_for_log_lines(log_file, index + 2)
            await asyncio.sleep(0)
        assert time.monotonic() - started < 5
        assert not stderr.writable.is_set()
    finally:
        unstall.cancel()
        stderr.writable.set()
    # One record stalled in the write and three filled the queue; the other four were dropped.
    _wait_for_stream_lines(stderr, 5)
    logger.info("logged_after_stall")
    logging.shutdown()

    records = [json.loads(line) for line in stderr.getvalue().splitlines()]
    assert [(record["event"], record.get("index"), record.get("dropped_records")) for record in records] == [
        ("Logging initialized", None, None),
        ("logged_during_stall", 0, None),
        ("logged_during_stall", 1, None),
        ("logged_during_stall", 2, None),
        ("logged_during_stall", 3, None),
        ("Log output dropped records while its writes were stalled", None, 4),
        ("logged_after_stall", None, None),
    ]
    assert records[5]["log_output"] == "stderr"
    file_records = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert [(record["event"], record.get("index")) for record in file_records] == [
        ("Logging initialized", None),
        *[("logged_during_stall", index) for index in range(8)],
        ("logged_after_stall", None),
    ]


def test_stderr_stays_off_the_logging_thread_after_another_logging_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later `dictConfig`, like uvicorn's, drains stderr and leaves its next writes to the writer thread."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    stderr = _StallingLogStream(io.StringIO())
    monkeypatch.setattr(sys, "stderr", stderr)
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    logging.config.dictConfig({"version": 1, "disable_existing_loggers": False})
    # The `dictConfig` closed the handler, which wrote every record it had queued.
    assert len(stderr.getvalue().splitlines()) == 1
    stderr.writable.clear()
    unstall = threading.Timer(10, stderr.writable.set)
    unstall.start()
    try:
        started = time.monotonic()
        get_logger("tests.logging").info("logged_after_another_config")
        assert stderr.stalled.wait(SETTLE_TIMEOUT_SECONDS)
        assert time.monotonic() - started < 5
        assert not stderr.writable.is_set()
    finally:
        unstall.cancel()
        stderr.writable.set()
    # The `dictConfig` also took the handler off the list `logging.shutdown` closes.
    for handler in logging.getLogger().handlers:
        handler.close()

    events = [json.loads(line)["event"] for line in stderr.getvalue().splitlines()]
    assert events == ["Logging initialized", "logged_after_another_config"]


def test_records_logged_before_an_uncaught_exception_precede_its_traceback(tmp_path: Path) -> None:
    """The writer thread writes its queued records before Python prints the traceback that ends the program."""
    child = """
import sys
from pathlib import Path

from mindroom.constants import RuntimePaths
from mindroom.logging_config import get_logger, setup_logging

root = Path(sys.argv[1])
setup_logging(
    runtime_paths=RuntimePaths(
        config_path=root / "config.yaml",
        config_dir=root,
        env_path=root / ".env",
        storage_root=root / "mindroom_data",
    ),
)
for index in range(2000):
    get_logger("tests.child").info("logged_before_exception", index=index)
raise RuntimeError("uncaught_after_logging")
"""

    result = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path)],
        env={**os.environ, "MINDROOM_LOG_FORMAT": "json"},
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )

    assert result.returncode == 1
    lines = result.stderr.splitlines()
    traceback_start = lines.index("Traceback (most recent call last):")
    records = [json.loads(line) for line in lines[:traceback_start]]
    assert [record["event"] for record in records] == ["Logging initialized"] + ["logged_before_exception"] * 2000
    assert lines[-1] == "RuntimeError: uncaught_after_logging"


def test_stalled_log_file_does_not_hold_back_an_uncaught_exception_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stalling_log_files: list[_StallingLogStream],
) -> None:
    """The exception hook writes queued stderr records only, so a stalled log file cannot delay the traceback."""
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    [log_stream] = stalling_log_files
    log_stream.writable.clear()
    hooked: list[type[BaseException]] = []
    monkeypatch.setattr(logging_config, "_previous_excepthook", lambda exc_type, *_: hooked.append(exc_type))
    try:
        get_logger("tests.logging").info("logged_during_file_stall")
        assert log_stream.stalled.wait(SETTLE_TIMEOUT_SECONDS)
        hook = threading.Thread(
            target=logging_config._flush_logs_before_excepthook,
            args=(RuntimeError, RuntimeError(), None),
        )
        hook.start()
        hook.join(SETTLE_TIMEOUT_SECONDS)
        assert not hook.is_alive()
        assert hooked == [RuntimeError]
    finally:
        log_stream.writable.set()
    logging.shutdown()


def test_log_file_keeps_its_records_after_another_logging_config(tmp_path: Path) -> None:
    """A later `dictConfig`, like the one uvicorn runs for the API server, leaves the file receiving records to exit."""
    child = """
import logging.config
import sys
from pathlib import Path

from mindroom.constants import RuntimePaths
from mindroom.logging_config import get_logger, setup_logging

root = Path(sys.argv[1])
setup_logging(
    runtime_paths=RuntimePaths(
        config_path=root / "config.yaml",
        config_dir=root,
        env_path=root / ".env",
        storage_root=root / "mindroom_data",
    ),
)
logging.config.dictConfig({"version": 1, "disable_existing_loggers": False})
for index in range(1000):
    get_logger("tests.child").info("logged_after_another_config", index=index)
"""

    subprocess.run(
        [sys.executable, "-c", child, str(tmp_path)],
        env={**os.environ, "MINDROOM_LOG_FORMAT": "json"},
        capture_output=True,
        check=True,
        timeout=60,
    )

    [log_file] = (tmp_path / "mindroom_data" / "logs").glob("mindroom_*.log")
    records = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert [record["event"] for record in records] == ["Logging initialized"] + ["logged_after_another_config"] * 1000
    assert [record["index"] for record in records[1:]] == list(range(1000))


def test_log_file_writer_survives_a_failed_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A reopen that fails once, as a stalled network file system can, loses that record but not later ones."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    log_file = current_log_file()
    assert log_file is not None
    # Closes the log file, which the writer reopens for the next record.
    logging.config.dictConfig({"version": 1, "disable_existing_loggers": False})
    open_file = logging.FileHandler._open
    failed_opens: list[str] = []

    def open_failing_once(handler: logging.FileHandler) -> TextIO:
        if not failed_opens:
            failed_opens.append(handler.baseFilename)
            msg = "Stale file handle"
            raise OSError(msg)
        return open_file(handler)

    monkeypatch.setattr(logging.FileHandler, "_open", open_failing_once)
    logger = get_logger("tests.logging")
    logger.info("lost_to_failed_reopen")
    logger.info("logged_after_failed_reopen")
    for handler in logging.getLogger().handlers:
        handler.close()

    assert failed_opens == [str(log_file)]
    assert "Stale file handle" in capsys.readouterr().err
    events = [json.loads(line)["event"] for line in log_file.read_text().splitlines()]
    assert events == ["Logging initialized", "logged_after_failed_reopen"]


@pytest.mark.parametrize("rendered", [False, True], ids=["uvicorn-args", "rendered-message"])
def test_access_logs_scrub_only_the_report_view_link(*, rendered: bool) -> None:
    """Access logs retain the slug, asset, and status but not the signed segment or query."""
    segment = "~1700000000." + "a" * 64
    report = "/mount/reports/public/pub_" + "b" * 32
    line = '%s - "%s %s HTTP/%s" %d'
    logger = logging.getLogger("uvicorn.access")
    formatter = AccessFormatter('%(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False)
    for path, safe in (
        (f"{report}/{segment}/app.js?v=2", f"{report}/{REDACTED}/app.js"),
        (f"{report}/{segment}", f"{report}/{REDACTED}"),
        (f"{report}/{segment}.js", f"{report}/{segment}.js"),
        (f"/assets/{segment}/app.js", f"/assets/{segment}/app.js"),
    ):
        args = ("127.0.0.1:8000", "GET", path, "1.1", 206)
        record = logger.makeRecord(logger.name, logging.INFO, __file__, 0, line, args, None)
        if rendered:
            record = logger.makeRecord(logger.name, logging.INFO, __file__, 0, formatter.format(record), (), None)
        assert logger.filter(record)
        output = record.getMessage() if rendered else formatter.format(record)
        assert output == f'127.0.0.1:8000 - "GET {safe} HTTP/1.1" 206 Partial Content'


def test_outbound_httpx_get_logs_request_without_its_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The app's log sinks retain request diagnostics without changing the provider's input."""
    monkeypatch.setenv("MINDROOM_LOG_FORMAT", "json")
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    query = "invented search 雪"

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.params["term"] == query
        return httpx.Response(200)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        response = client.get("https://search.example/esearch.fcgi", params={"term": query})
    for handler in logging.getLogger().handlers:
        handler.flush()

    assert response.status_code == 200
    assert response.request.url.params["term"] == query
    log_file = current_log_file()
    assert log_file is not None
    for output in (capsys.readouterr().err, log_file.read_text(encoding="utf-8")):
        assert response.request.url.query.decode() not in output
        assert query not in output
        [event] = [record["event"] for line in output.splitlines() if (record := json.loads(line))["logger"] == "httpx"]
        assert event == 'HTTP Request: GET https://search.example/esearch.fcgi "HTTP/1.1 200 OK"'


@pytest.mark.parametrize(
    ("logger_name", "template", "args", "expected"),
    [
        (
            "urllib3.connectionpool",
            '%s://%s:%s "%s %s %s" %s %s',
            ("https", "search.example", 443, "GET", "/find?q=invented+search", "HTTP/1.1", 200, 0),
            'https://search.example:443 "GET /find HTTP/1.1" 200 0',
        ),
        (
            "urllib3.connectionpool",
            "Retrying (%r) after connection broken by '%r': %s",
            (0, OSError("invented search"), "/find?q=invented+search"),
            "Retrying (0) after connection broken by ''OSError'': /find",
        ),
        (
            "urllib3.connectionpool",
            "Retry: %s",
            ("/find?q=invented+search",),
            "Retry: /find",
        ),
        *[
            (
                name,
                "Redirecting %s -> %s",
                ("/find?q=invented+search", "/next?q=invented+search"),
                "Redirecting /find -> /next",
            )
            for name in ("urllib3.connectionpool", "urllib3.poolmanager")
        ],
        (
            "urllib3.util.retry",
            "Incremented Retry for (url='%s'): %r",
            ("/find?q=invented+search", 1),
            "Incremented Retry for (url='/find'): 1",
        ),
        (
            "arxiv",
            "Requesting page (first: %r, try: %d): %s",
            (True, 0, "https://search.example/query?search_query=invented+search"),
            "Requesting page (first: True, try: 0): https://search.example/query",
        ),
        (
            "arxiv",
            "Giving up (try %d): %s",
            (1, ValueError("invented search")),
            "Giving up (try 1): ValueError",
        ),
        (
            "ddgs.ddgs",
            "Error in engine %s: %r",
            ("duckduckgo", ValueError("invented search")),
            "Error in engine duckduckgo: 'ValueError'",
        ),
        (
            "urllib3.connectionpool",
            "Status %d from target %s, method %s: %s",
            (503, "/find?q=invented+search", "GET", OSError("invented failure")),
            "Status 503 from target /find, method GET: OSError",
        ),
        (
            "urllib3.poolmanager",
            "Destination %s, source %s",
            ("next?q=invented+search", "https://search.example/find?q=invented+search"),
            "Destination next, source https://search.example/find",
        ),
        (
            "arxiv",
            "Page %s failed with %s (try %d)",
            ("https://search.example/query?search_query=invented+search", ValueError("invented failure"), 1),
            "Page https://search.example/query failed with ValueError (try 1)",
        ),
    ],
)
def test_outbound_sdk_log_records_keep_only_safe_diagnostics(
    caplog: pytest.LogCaptureFixture,
    logger_name: str,
    template: str,
    args: tuple[object, ...],
    expected: str,
) -> None:
    """Pinned SDKs can emit each of these records before control returns to the search tool."""
    with caplog.at_level(logging.DEBUG, logger=logger_name):
        logging.getLogger(logger_name).log(logging.DEBUG, template, *args)
    assert caplog.messages == [expected]


def test_urllib3_retry_keeps_the_real_retry_state_without_its_query(caplog: pytest.LogCaptureFixture) -> None:
    """Use the pinned retry emitter without opening a connection."""
    url = "/find?q=synthetic-search"
    retry = urllib3.Retry(total=2)
    with caplog.at_level(logging.DEBUG, logger="urllib3.util.retry"):
        remaining = retry.increment(method="GET", url=url, response=urllib3.HTTPResponse(status=503))

    assert remaining.history[-1].url == url
    [message] = caplog.messages
    assert "url='/find'" in message
    assert "Retry(total=1," in message
    assert "synthetic-search" not in message


def test_sdk_filter_leaves_non_targets_and_unrelated_loggers_unchanged(caplog: pytest.LogCaptureFixture) -> None:
    """Only structured targets on the known emitters are recognized."""
    with (
        caplog.at_level(logging.DEBUG, logger="urllib3.connectionpool"),
        caplog.at_level(logging.DEBUG, logger="urllib3.unrelated"),
    ):
        logging.getLogger("urllib3.connectionpool").debug("%s | %s", "Question? No.", "/find#anchor?part")
        logging.getLogger("urllib3.unrelated").debug("URL: %s", "/find?q=unrelated")

    assert caplog.messages == ["Question? No. | /find#anchor?part", "URL: /find?q=unrelated"]


def test_arxiv_log_does_not_require_the_optional_sdk(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Synthetic arXiv error records can be filtered without loading the optional package."""
    monkeypatch.setitem(sys.modules, "arxiv", None)
    with caplog.at_level(logging.DEBUG, logger="arxiv"):
        logging.getLogger("arxiv").debug("Giving up (try %d): %s", 1, ValueError("invented search"))
    assert caplog.messages == ["Giving up (try 1): ValueError"]


@pytest.mark.parametrize(
    ("suffix", "label"),
    [("?q=invented+search", "HTTPError (HTTP 429)"), ("#part?not-a-query", None)],
)
def test_requests_error_log_label_depends_on_its_prepared_query(
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
    label: str | None,
) -> None:
    """Requests failures do not depend on arXiv, and query-free errors keep their existing messages."""
    monkeypatch.setitem(sys.modules, "arxiv", None)
    response = requests.Response()
    response.status_code = 429
    response.request = requests.Request("GET", f"https://search.example/find{suffix}").prepare()
    error = requests.HTTPError("invented failure", response=response)

    assert logging_config.exception_log_label(error) == label


@pytest.mark.parametrize(("name", "url_type"), [("httpx", httpx.URL), ("httpx2", httpx2.URL)])
def test_httpx_filters_keep_url_arguments_typed(
    caplog: pytest.LogCaptureFixture,
    name: str,
    url_type: type[httpx.URL | httpx2.URL],
) -> None:
    """The central filter handles typed URL arguments even outside the standard request template."""
    url = url_type("https://search.example/find?q=synthetic-search")
    with caplog.at_level(logging.DEBUG, logger=name):
        logging.getLogger(name).debug("Request target: %s", url)
    assert caplog.messages == ["Request target: https://search.example/find"]
    [record] = caplog.records
    assert isinstance(record.args, tuple)
    assert isinstance(record.args[0], url_type)
    assert url.params["q"] == "synthetic-search"


@pytest.mark.parametrize("template", ["Request options: %s", "Preparing API call: %r"])
def test_anthropic_debug_omits_request_options_only(caplog: pytest.LogCaptureFixture, template: str) -> None:
    """The pinned SDK options record can include messages, unlike its separate transport event."""
    logger = logging.getLogger("anthropic._base_client")
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        logger.debug(
            template,
            {"method": "POST", "url": "/v1/messages", "json_data": {"messages": [{"content": "synthetic user text"}]}},
        )
        logger.debug("Sending HTTP Request: %s %s", "POST", "https://api.example/v1/messages")
        logger.debug("Transport status: %(status)d", {"status": 200})
    assert caplog.messages == ["Sending HTTP Request: POST https://api.example/v1/messages", "Transport status: 200"]


def test_anthropic_sdk_keeps_transport_and_retry_without_request_options(caplog: pytest.LogCaptureFixture) -> None:
    """Exercise the pinned SDK's real request, transport, and retry emitters without network access."""
    attempts: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert json.loads(request.content)["messages"][0]["content"] == "synthetic prompt marker"
        attempts.append(request)
        if len(attempts) == 1:
            return httpx2.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "busy"}})
        return httpx2.Response(200, json={"input_tokens": 7})

    with (
        httpx2.Client(transport=httpx2.MockTransport(respond), trust_env=False) as transport,
        Anthropic(api_key="synthetic-api-key", base_url="https://api.example", http_client=transport) as client,
        caplog.at_level(logging.DEBUG, logger="anthropic._base_client"),
    ):
        counted = client.messages.count_tokens(
            model="fixture",
            messages=[{"role": "user", "content": "synthetic prompt marker"}],
        )

    assert counted.input_tokens == 7
    assert len(attempts) == 2
    assert caplog.messages.count("Sending HTTP Request: POST https://api.example/v1/messages/count_tokens") == 2
    assert any(line.startswith("Retrying request to /v1/messages/count_tokens") for line in caplog.messages)
    assert any('"429 ' in line for line in caplog.messages)
    assert "synthetic prompt marker" not in caplog.text


def test_oxylabs_http_error_uses_active_exception_not_log_site(caplog: pytest.LogCaptureFixture) -> None:
    """Both a body and a traceback inside a typed HTTP failure can echo query data."""
    logger = logging.getLogger("oxylabs.internal.api")
    response = requests.Response()
    response.status_code = 429
    with caplog.at_level(logging.ERROR, logger=logger.name):
        try:
            msg = "synthetic request failure"
            raise requests.HTTPError(msg, response=response)  # noqa: TRY301 - exercise the SDK's active handler
        except requests.HTTPError:
            logger.exception("The response body was %s", "synthetic response payload")
        logger.error("Unrelated error")

    [failed, unrelated] = caplog.records
    assert failed.getMessage().startswith("Oxylabs request failed: HTTPError status=429 text_shape=")
    assert failed.exc_info is None
    assert unrelated.getMessage() == "Unrelated error"
    assert "synthetic" not in caplog.text


@pytest.mark.parametrize(
    "name",
    [f"{package}.{protocol}" for package in ("httpcore", "httpcore2") for protocol in ("http11", "http2")],
)
def test_httpcore_debug_trace_keeps_the_event_not_formatted_fields(caplog: pytest.LogCaptureFixture, name: str) -> None:
    """Do not depend on the response-header value's field name or parse other diagnostic messages."""
    logger = logging.getLogger(name)
    with caplog.at_level(logging.DEBUG, logger=name):
        logger.debug("receive_response_headers.complete headers=[('location', '/find?q=synthetic-search')] status=307")
        logger.debug("send_request_headers.started request=<synthetic request>")
        logger.debug("receive_response_headers.failed exception=ValueError('synthetic failure')")
        logger.debug("receive_response_headers.complete")
        logger.debug("Unrelated message: diagnostics=retained")
        logger.debug("values.complete ready")
        logger.debug("values.complete count=%s", 2)

    assert caplog.messages == [
        "receive_response_headers.complete",
        "send_request_headers.started",
        "receive_response_headers.failed",
        "receive_response_headers.complete",
        "Unrelated message: diagnostics=retained",
        "values.complete ready",
        "values.complete count=2",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("client_type", "name"), [(httpx.AsyncClient, "httpx"), (httpx2.AsyncClient, "httpx2")])
async def test_outbound_redirect_debug_omits_header_contents(
    caplog: pytest.LogCaptureFixture,
    client_type: type[httpx.AsyncClient | httpx2.AsyncClient],
    name: str,
) -> None:
    """Exercise both real HTTP transports rather than bypassing their loggers with MockTransport."""
    app = FastAPI()

    @app.get("/find")
    async def redirect() -> RedirectResponse:
        return RedirectResponse("/result?q=synthetic-search-marker")

    @app.get("/result")
    async def result(q: str) -> str:
        return q

    listener = socket.create_server(("127.0.0.1", 0))
    base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        with caplog.at_level(logging.DEBUG):
            async with client_type(base_url=base_url, follow_redirects=True, trust_env=False) as client:
                response = await client.get("/find")
    finally:
        server.should_exit = True
        await serving

    assert response.json() == "synthetic-search-marker"
    assert "synthetic-search-marker" not in caplog.text
    core = "httpcore" if name == "httpx" else "httpcore2"
    core_messages = [record.getMessage() for record in caplog.records if record.name == f"{core}.http11"]
    assert core_messages.count("receive_response_headers.complete") == 2
    assert [record.getMessage() for record in caplog.records if record.name == name] == [
        f'HTTP Request: GET {base_url}/find "HTTP/1.1 307 Temporary Redirect"',
        f'HTTP Request: GET {base_url}/result "HTTP/1.1 200 OK"',
    ]


@pytest.mark.asyncio
async def test_api_request_logs_record_paths_without_their_query(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The API's request lines name each path, but leave out a query such as an OAuth callback's code."""
    setup_logging(level="INFO", runtime_paths=_runtime_paths(tmp_path))
    app = FastAPI()

    @app.get("/api/oauth/{provider_id}/callback")
    async def callback(provider_id: str) -> str:
        return provider_id

    @app.get("/api/health")
    async def health() -> str:
        return "ok"

    @app.websocket("/api/stream")
    async def stream(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.close()

    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    # Built after `setup_logging`, as for `mindroom run`, so uvicorn's own logging config is the last one applied.
    server = uvicorn.Server(uvicorn.Config(app, log_level="info", ws="websockets-sansio"))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        # The socket already listens, so requests wait in its backlog until the server starts accepting.
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            callback_response = await client.get(
                "/api/oauth/google_drive/callback",
                params={"code": "authorization-code-value", "state": "state-value"},
            )
            health_response = await client.get("/api/health")
        async with (
            aiohttp.ClientSession() as session,
            session.ws_connect(f"ws://127.0.0.1:{port}/api/stream?token=websocket-token-value") as websocket,
        ):
            await websocket.receive()
    finally:
        server.should_exit = True
        await serving

    assert (callback_response.status_code, health_response.status_code) == (200, 200)
    captured = capsys.readouterr()
    request_log = captured.out + captured.err
    assert '"GET /api/oauth/google_drive/callback HTTP/1.1" 200' in request_log
    assert '"GET /api/health HTTP/1.1" 200' in request_log
    assert '"WebSocket /api/stream" [accepted]' in request_log
    for secret in ("authorization-code-value", "state-value", "websocket-token-value"):
        assert secret not in request_log


@pytest.mark.parametrize("ws", ["websockets-sansio", "websockets"])
@pytest.mark.asyncio
async def test_debug_logs_leave_out_websocket_headers_and_frames(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    ws: str,
) -> None:
    """At DEBUG, a WebSocket's handshake headers and frame contents stay out of the logs; its other records stay."""
    setup_logging(level="DEBUG", runtime_paths=_runtime_paths(tmp_path))
    app = FastAPI()

    @app.websocket("/api/stream")
    async def stream(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.receive_text()
        await websocket.send_text("reply-value")
        await websocket.close()

    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="debug", ws=ws))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        async with (
            aiohttp.ClientSession() as session,
            session.ws_connect(
                f"ws://127.0.0.1:{port}/api/stream?token=query-value",
                headers={"Authorization": "Bearer authorization-value", "Cookie": "session=cookie-value"},
            ) as websocket,
        ):
            await websocket.send_str("frame-value")
            assert (await websocket.receive()).data == "reply-value"
    finally:
        server.should_exit = True
        await serving

    captured = capsys.readouterr()
    debug_log = captured.out + captured.err
    assert '"WebSocket /api/stream" [accepted]' in debug_log
    assert "= connection is OPEN" in debug_log
    for secret in ("query-value", "authorization-value", "cookie-value", "frame-value", "reply-value"):
        assert secret not in debug_log
