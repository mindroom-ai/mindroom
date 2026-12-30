"""The primary reads a worker call's streamed progress, keep-alives, and result line."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Self

import httpx
import pytest

from mindroom.llm.media import Image
from mindroom.tool_jobs.control import JobControl, job_control_context
from mindroom.tool_system import worker_proxy_client
from mindroom.tool_system.media_transport import encode_media_result
from mindroom.tool_system.progress import tool_progress_reporter
from mindroom.tool_system.runtime_context import CallOutputStream
from mindroom.tool_system.tool_function import ToolOutcome, ToolValue
from mindroom.tool_system.worker_proxy_client import (
    WorkerCallCancellation,
    WorkerProxyClientConfig,
    _ndjson_lines,
    execute_worker_proxy_request,
)
from mindroom.workers.in_use import _touch_workers_in_flight
from mindroom.workers.models import WorkerHandle
from mindroom.workers.protocol import WORKER_PROTOCOL_VERSION, ExecuteRequest, ExecuteResponse

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


_REQUEST = ExecuteRequest(protocol=WORKER_PROTOCOL_VERSION, tool_name="shell", function_name="run_shell_command")


class _Manager:
    cleanup_locator = "local:test"

    def __init__(self) -> None:
        self.touched: list[str] = []
        self.failures: list[tuple[str, bool]] = []

    def touch_worker(self, worker_key: str, *, now: float | None = None) -> None:
        del now
        self.touched.append(worker_key)

    def record_failure(self, worker_key: str, failure_reason: str, *, stop: bool = True, **_kwargs: object) -> None:
        del worker_key
        self.failures.append((failure_reason, stop))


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
    *,
    before_post: Callable[[int], None] | None = None,
) -> type:
    class _Client:
        def __init__(self, *, timeout: float) -> None:
            del timeout
            seen.append({"client": self})

        def post(self, url: str, **kwargs: Any) -> httpx.Response:  # noqa: ANN401
            assert posts is not None
            posts.append((url, kwargs["json"]))
            if before_post is not None:
                before_post(kwargs["json"]["seq"])
            return httpx.Response(200, json={"open": not kwargs["json"]["eof"]}, request=httpx.Request("POST", url))

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            seen.append({"closed": True})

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
    lines: Callable[[dict[str, Any]], Iterator[str]] | None = None,
    *,
    worker_handle: WorkerHandle = _HANDLE,
    manager: _Manager | None = None,
    seen: list[dict[str, Any]] | None = None,
    timeout: float = 7.0,
    cancellation: WorkerCallCancellation | None = None,
    on_frame: Callable[[dict[str, object]], None] | None = None,
    stream: Any = None,  # noqa: ANN401
    posts: list[tuple[str, object]] | None = None,
    before_post: Callable[[int], None] | None = None,
) -> object:
    client_factory = (
        httpx.Client if lines is None else _client(lines, [] if seen is None else seen, posts, before_post=before_post)
    )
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
        worker_handle=worker_handle,
        worker_manager=manager or _Manager(),
        client_factory=client_factory,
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
    assert manager.failures == [("Sandbox proxy stream ended without a result.", True)]


def test_a_truncated_http_answer_records_failure_without_stopping_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A chunked response that breaks off still raises, but the next call should recheck the worker."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    class _TruncatedAnswer(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b'13\r\n{"keepalive":true}\n\r\n')  # No terminating chunk.

    manager = _Manager()
    with ThreadingHTTPServer(("127.0.0.1", 0), _TruncatedAnswer) as server:
        serving = threading.Thread(target=server.serve_forever)
        serving.start()
        endpoint = f"http://127.0.0.1:{server.server_port}/api/sandbox-runner/execute"
        try:
            with pytest.raises(httpx.RemoteProtocolError, match="incomplete chunked read") as exc:
                _execute(manager=manager, worker_handle=replace(_HANDLE, endpoint=endpoint))
        finally:
            server.shutdown()
            serving.join()

    assert manager.failures == [(str(exc.value), False)]
    assert manager.touched == []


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
    assert seen.count({"closed": True}) == 1
    # Once the call ended, nothing writes through its closed client.
    assert stream.write_stdin is None


@pytest.mark.parametrize("stdin_outcome", ["answer", "cancelled", "timeout"])
def test_execute_result_leaves_client_open_until_stdin_post_finishes(stdin_outcome: str) -> None:
    """Returning the result detaches stdin without closing the client under its active POST."""
    seen: list[dict[str, Any]] = []
    finish_execute = threading.Event()
    finish_post = threading.Event()

    async def run() -> None:
        loop = asyncio.get_running_loop()
        stream = CallOutputStream(loop)
        writer_ready = asyncio.Event()
        post_started = asyncio.Event()

        def lines(_payload: dict[str, Any]) -> Iterator[str]:
            loop.call_soon_threadsafe(writer_ready.set)
            assert finish_execute.wait(10)
            yield _result("done")

        def before_post(seq: int) -> None:
            assert seq == 0, "A stale stdin writer reached the client"
            loop.call_soon_threadsafe(post_started.set)
            assert finish_post.wait(10)
            if stdin_outcome == "timeout":
                msg = "stdin answer lost"
                raise httpx.ReadTimeout(msg)

        execute = asyncio.create_task(
            asyncio.to_thread(
                _execute,
                lines,
                cancellation=WorkerCallCancellation(),
                seen=seen,
                stream=stream,
                posts=[],
                before_post=before_post,
            ),
        )
        try:
            async with asyncio.timeout(5):
                await writer_ready.wait()
                writer = stream.write_stdin
                assert writer is not None
                stdin = asyncio.create_task(writer(0, "aGk=", False))
                await post_started.wait()
                if stdin_outcome == "cancelled":
                    stdin.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await stdin

                finish_execute.set()
                assert await execute == "done"
                assert stream.write_stdin is None
                assert {"closed": True} not in seen, "The client closed while the stdin POST was still running"
                assert await writer(1, "", True) is False

                finish_post.set()
                if stdin_outcome == "timeout":
                    with pytest.raises(TimeoutError):
                        await stdin
                elif stdin_outcome == "answer":
                    assert await stdin is True
        finally:
            finish_execute.set()
            finish_post.set()

    asyncio.run(run())  # Join the actual POST thread even when its awaiter was cancelled.
    assert seen.count({"closed": True}) == 1


def test_a_call_keeps_its_worker_from_idle_cleanup_while_it_runs() -> None:
    """Idle cleanup touches every worker with a call in flight first, and only those."""
    during: list[str] = []
    manager = _Manager()

    def lines(_payload: dict[str, Any]) -> Iterator[str]:
        _touch_workers_in_flight(manager)
        during.extend(manager.touched)
        yield _result("done")

    _execute(lines, manager=manager)
    manager.touched.clear()
    _touch_workers_in_flight(manager)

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
