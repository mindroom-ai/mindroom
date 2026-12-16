"""The primary reads a worker call's streamed progress, keep-alives, and result line."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Self

import httpx
import pytest

from mindroom.llm.media import Image
from mindroom.tool_jobs.control import JobControl, job_control_context
from mindroom.tool_system import worker_proxy_client
from mindroom.tool_system.media_transport import encode_media_result
from mindroom.tool_system.progress import tool_progress_reporter
from mindroom.tool_system.tool_function import ToolOutcome, ToolValue
from mindroom.tool_system.worker_proxy_client import (
    WorkerCallCancellation,
    WorkerProxyClientConfig,
    _ndjson_lines,
    execute_worker_proxy_request,
)
from mindroom.workers.in_flight import touch_workers_in_flight
from mindroom.workers.models import WorkerHandle
from mindroom.workers.protocol import WORKER_PROTOCOL_VERSION, ExecuteRequest, ExecuteResponse

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


_REQUEST = ExecuteRequest(protocol=WORKER_PROTOCOL_VERSION, tool_name="shell", function_name="run_shell_command")


class _Manager:
    cleanup_locator = "local:test"

    def __init__(self) -> None:
        self.touched: list[str] = []
        self.failures: list[str] = []

    def touch_worker(self, worker_key: str, *, now: float | None = None) -> None:
        del now
        self.touched.append(worker_key)

    def record_failure(self, worker_key: str, failure_reason: str, **_kwargs: object) -> None:
        del worker_key
        self.failures.append(failure_reason)


class _StreamedResponse:
    status_code = 200

    def __init__(self, lines: Callable[[], Iterator[str]]) -> None:
        self._lines = lines
        self.closed = False

    def raise_for_status(self) -> None:
        return

    def read(self) -> bytes:
        return b""

    def iter_bytes(self) -> Iterator[bytes]:
        for line in self._lines():
            yield line.encode() + b"\n"


def _client(
    lines: Callable[[dict[str, Any]], Iterator[str]],
    seen: list[dict[str, Any]],
    posts: list[tuple[str, object]] | None = None,
) -> type:
    class _Client:
        def __init__(self, *, timeout: float) -> None:
            del timeout
            seen.append({"client": self})

        def post(self, url: str, **kwargs: Any) -> httpx.Response:  # noqa: ANN401
            assert posts is not None
            posts.append((url, kwargs["json"]))
            return httpx.Response(200, json={"open": not kwargs["json"]["eof"]}, request=httpx.Request("POST", url))

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            return

        @contextmanager
        def stream(self, method: str, url: str, **kwargs: Any) -> Iterator[_StreamedResponse]:  # noqa: ANN401
            assert method == "POST"
            assert url == "http://worker/api/sandbox-runner/execute"
            seen.append(kwargs)
            response = _StreamedResponse(lambda: lines(kwargs["json"]))
            try:
                yield response
            finally:
                response.closed = True

    return _Client


_HANDLE = WorkerHandle(
    worker_id="worker-1",
    worker_key="agent:test",
    endpoint="http://worker/api/sandbox-runner/execute",
    auth_token="token",  # noqa: S106
    status="ready",
    backend_name="docker",
    last_used_at=0.0,
    created_at=0.0,
)


def _execute(
    lines: Callable[[dict[str, Any]], Iterator[str]],
    *,
    manager: _Manager | None = None,
    seen: list[dict[str, Any]] | None = None,
    timeout: float = 7.0,
    cancellation: WorkerCallCancellation | None = None,
    on_frame: Callable[[dict[str, object]], None] | None = None,
    stream: Any = None,  # noqa: ANN401
    posts: list[tuple[str, object]] | None = None,
    client_factory: type | None = None,
) -> object:
    return execute_worker_proxy_request(
        config=WorkerProxyClientConfig(
            proxy_url=None,
            proxy_token=None,
            proxy_timeout_seconds=timeout,
            credential_lease_ttl_seconds=60,
            credential_policy={},
            lease_tool_credentials=False,
        ),
        request=_REQUEST,
        credentials_manager=None,
        worker_target=None,
        worker_handle=_HANDLE,
        worker_manager=manager or _Manager(),
        client_factory=client_factory or _client(lines, [] if seen is None else seen, posts),
        cancellation=cancellation,
        stream=stream,
        on_frame=on_frame,
    )


def _result(result: object) -> str:
    return json.dumps({"ok": True, "result": result, "error": None, "failure_kind": None})


def test_progress_and_keepalives_come_before_the_result() -> None:
    """Progress reaches whoever owns the call; keep-alives only keep the stream open."""
    reports: list[str] = []

    def lines(_payload: dict[str, Any]) -> Iterator[str]:
        yield json.dumps({"progress": "step 1"})
        yield json.dumps({"keepalive": True})
        yield json.dumps({"progress": "step 2"})
        yield _result("done")

    with tool_progress_reporter(reports.append):
        assert _execute(lines) == "done"
    assert reports == ["step 1", "step 2"]


def test_a_stream_that_ends_without_a_result_is_a_worker_failure() -> None:
    """A runner that died mid-call leaves no result line, which says the worker failed."""
    manager = _Manager()

    def lines(_payload: dict[str, Any]) -> Iterator[str]:
        yield json.dumps({"keepalive": True})

    with pytest.raises(RuntimeError, match="ended without a result"):
        _execute(lines, manager=manager)
    assert manager.failures == ["Sandbox proxy stream ended without a result."]


def _dropped_answer(_payload: dict[str, Any]) -> Iterator[str]:
    yield json.dumps({"keepalive": True})
    msg = "peer closed connection without sending complete message body (incomplete chunked read)"
    raise httpx.RemoteProtocolError(msg)


def _probing_client(monkeypatch: pytest.MonkeyPatch, status: int | None, probed: list[str]) -> type:
    """A real-client stand-in whose stream drops its answer and whose health probe answers ``status``, or refuses."""
    streaming: type[Any] = _client(_dropped_answer, [])

    class _Probing(streaming):
        def __init__(self, *, timeout: float, **_kwargs: object) -> None:
            super().__init__(timeout=timeout)

        def get(self, url: str) -> httpx.Response:
            probed.append(url)
            request = httpx.Request("GET", url)
            if status is None:
                msg = "connection refused"
                raise httpx.ConnectError(msg, request=request)
            return httpx.Response(status, request=request)

    monkeypatch.setattr(worker_proxy_client, "_REAL_HTTPX_CLIENT", _Probing)
    return _Probing


def test_a_dropped_answer_from_a_healthy_worker_leaves_it_running(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stopping the worker would end every other command it runs, so a worker that still answers stays."""
    probed: list[str] = []
    factory = _probing_client(monkeypatch, 200, probed)
    manager = _Manager()

    with pytest.raises(httpx.RemoteProtocolError):
        _execute(_dropped_answer, manager=manager, client_factory=factory)
    assert probed == ["http://worker/healthz"]
    assert manager.failures == []
    assert manager.touched == ["agent:test"]


@pytest.mark.parametrize("status", [503, None])
def test_a_dropped_answer_from_a_worker_that_fails_its_probe_is_a_worker_failure(
    monkeypatch: pytest.MonkeyPatch,
    status: int | None,
) -> None:
    """A worker that no longer answers its health probe, or answers it with an error, is stopped."""
    probed: list[str] = []
    factory = _probing_client(monkeypatch, status, probed)
    manager = _Manager()

    with pytest.raises(httpx.RemoteProtocolError):
        _execute(_dropped_answer, manager=manager, client_factory=factory)
    assert probed == ["http://worker/healthz"]
    assert len(manager.failures) == 1
    assert "peer closed connection" in manager.failures[0]


def test_only_a_job_call_runs_past_its_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call that holds a reply keeps its limit however many keep-alives arrive; a job call has none."""
    clock = iter(range(100))
    monkeypatch.setattr("mindroom.tool_system.worker_proxy_client.time.monotonic", lambda: float(next(clock)))

    def lines(payload: dict[str, Any]) -> Iterator[str]:
        for _ in range(20):
            yield json.dumps({"keepalive": True})
        yield _result(payload["run_as_job"])

    manager = _Manager()
    with pytest.raises(httpx.ReadTimeout):
        _execute(lines, manager=manager, timeout=5.0)
    assert manager.failures == []
    with job_control_context(JobControl()):
        assert _execute(lines, timeout=5.0) is True


def test_a_cancelled_call_stops_reading_at_the_next_frame() -> None:
    """Once its caller stops waiting, the call drops its stream, which stops it at the runner."""
    cancellation = WorkerCallCancellation()
    read_after_cancel = threading.Event()

    def lines(_payload: dict[str, Any]) -> Iterator[str]:
        cancellation.cancel()
        yield json.dumps({"keepalive": True})
        read_after_cancel.set()
        yield _result("too late")

    with pytest.raises(asyncio.CancelledError):
        _execute(lines, cancellation=cancellation)
    assert not read_after_cancel.is_set()


@pytest.mark.parametrize("wait", [3.0, 0.0])
def test_a_cancelled_streamed_command_is_read_for_its_exit_alone(monkeypatch: pytest.MonkeyPatch, wait: float) -> None:
    """The exit that follows a stop says the command is gone; its output is dropped, and the wait for it is short."""
    monkeypatch.setattr(worker_proxy_client, "STOP_CONFIRMATION_SECONDS", wait)
    cancellation = WorkerCallCancellation()
    frames: list[dict[str, object]] = []
    read_after_exit = threading.Event()

    def lines(_payload: dict[str, Any]) -> Iterator[str]:
        cancellation.cancel()
        yield json.dumps({"t": "out", "b": "bGF0ZQ=="})
        yield json.dumps({"t": "exit", "cancelled": True})
        read_after_exit.set()
        yield _result("too late")

    with pytest.raises(asyncio.CancelledError):
        _execute(lines, cancellation=cancellation, on_frame=frames.append)
    assert frames == ([{"t": "exit", "cancelled": True}] if wait else [])
    assert not read_after_exit.is_set()


def test_time_spent_handing_frames_on_is_not_time_waited_for_the_runner() -> None:
    """A slow reader of a streamed command's output does not use up the time the call may take at the runner."""

    def lines(_payload: dict[str, Any]) -> Iterator[str]:
        for _ in range(3):
            yield json.dumps({"t": "out", "b": ""})
        yield _result("done")

    assert _execute(lines, timeout=0.3, on_frame=lambda _frame: time.sleep(0.2)) == "done"


def test_stdin_chunks_go_through_the_calls_own_client() -> None:
    """A streamed command's stdin reaches the runner over the client its call holds, not one opened per chunk."""
    seen: list[dict[str, Any]] = []
    posts: list[tuple[str, object]] = []
    answers: list[bool] = []
    stream = SimpleNamespace(write_stdin=None)
    cancellation = WorkerCallCancellation()

    def lines(_payload: dict[str, Any]) -> Iterator[str]:
        answers.append(asyncio.run(stream.write_stdin(0, "aGk=", False)))
        answers.append(asyncio.run(stream.write_stdin(1, "", True)))
        yield _result("done")

    assert _execute(lines, seen=seen, cancellation=cancellation, stream=stream, posts=posts) == "done"
    url = f"http://worker/api/sandbox-runner/execute/{cancellation.request_id}/stdin"
    chunk = {"protocol": WORKER_PROTOCOL_VERSION, "seq": 0, "b": "aGk=", "eof": False}
    assert posts == [(url, chunk), (url, chunk | {"seq": 1, "b": "", "eof": True})]
    assert answers == [True, False]
    assert len([entry for entry in seen if "client" in entry]) == 1
    # Once the call ended, nothing writes through its closed client.
    assert stream.write_stdin is None


def test_a_call_keeps_its_worker_from_idle_cleanup_while_it_runs() -> None:
    """Idle cleanup touches every worker with a call in flight first, and only those."""
    during: list[str] = []
    manager = _Manager()

    def lines(_payload: dict[str, Any]) -> Iterator[str]:
        touch_workers_in_flight(manager)
        during.extend(manager.touched)
        yield _result("done")

    _execute(lines, manager=manager)
    manager.touched.clear()
    touch_workers_in_flight(manager)

    assert during == ["agent:test"]
    assert manager.touched == []


def test_a_result_with_unicode_line_separators_arrives_whole() -> None:
    """Only a newline ends a streamed line, so text with U+2028, U+2029, or U+0085 in it is one result."""
    text = "a\u2028b\u2029c\x85d"
    body = (
        json.dumps({"keepalive": True}).encode()
        + b"\n"
        + json.dumps(
            {"ok": True, "result": text, "error": None, "failure_kind": None},
            ensure_ascii=False,
        ).encode()
    )
    manager = _Manager()

    class _Client:
        def __init__(self, *, timeout: float) -> None:
            del timeout

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            return

        @contextmanager
        def stream(self, method: str, url: str, **_kwargs: Any) -> Iterator[httpx.Response]:  # noqa: ANN401
            yield httpx.Response(200, content=body, request=httpx.Request(method, url))

    result = execute_worker_proxy_request(
        config=WorkerProxyClientConfig(
            proxy_url=None,
            proxy_token=None,
            proxy_timeout_seconds=7.0,
            credential_lease_ttl_seconds=60,
            credential_policy={},
            lease_tool_credentials=False,
        ),
        request=_REQUEST,
        credentials_manager=None,
        worker_target=None,
        worker_handle=_HANDLE,
        worker_manager=manager,
        client_factory=_Client,
    )

    assert result == text
    assert manager.failures == []


def test_streamed_lines_survive_any_chunk_boundary() -> None:
    """A line, or a character inside it, split across network chunks still arrives whole."""
    chunks = [b'{"a": "\xe2\x80', b'\xa8x"}\n{"b"', b": 1}\n", b'{"c": 2}']

    assert list(_ndjson_lines(iter(chunks))) == ['{"a": "\u2028x"}', '{"b": 1}', '{"c": 2}']


def test_worker_error_response_reconstructs_tool_outcome() -> None:
    """ExecuteResponse(is_error=True) reconstructs ToolOutcome across plain text, refusals, receipts, and media."""
    receipt: dict[str, object] = {
        "mindroom_tool_output": {
            "status": "saved_to_file",
            "path": "mindroom_tool_outputs/f.txt",
            "bytes": 100,
            "format": "text",
        },
    }
    media_env = encode_media_result(
        ToolValue(content="Exit code 2", images=(Image(content=b"png", mime_type="image/png"),)),
    )
    cfg = WorkerProxyClientConfig(None, None, 7.0, 60, {}, False)
    for wire, counts, content, saved, imgs in (
        ("Exit code 2\nStderr:\nboom", False, "Exit code 2\nStderr:\nboom", None, []),
        ("Error: refused", True, "Error: refused", None, []),
        (receipt, False, str(receipt), receipt, []),
        (media_env, False, "Exit code 2", None, [b"png"]),
    ):
        line = ExecuteResponse(ok=True, result=wire, is_error=True, counts_as_tool_failure=counts).model_dump_json()
        res = execute_worker_proxy_request(
            config=cfg,
            request=_REQUEST,
            credentials_manager=None,
            worker_target=None,
            worker_handle=_HANDLE,
            worker_manager=_Manager(),
            client_factory=_client(lambda _p, payload=line: iter([payload]), []),
        )
        assert isinstance(res, ToolOutcome)
        assert (res.content, res.is_error, res.counts_as_tool_failure, res.saved_output) == (
            content,
            True,
            counts,
            saved,
        )
        assert [img.content for img in res.images] == imgs
