"""HTTP client helpers for sandbox runner and dedicated worker proxy calls."""

from __future__ import annotations

import asyncio
import functools
import json
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future
from contextlib import AbstractContextManager, ExitStack, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import httpx
from pydantic import ValidationError

from mindroom.credentials.manager import load_scoped_credentials
from mindroom.credentials.policy import credential_service_policy
from mindroom.logging_config import get_logger
from mindroom.runtime_env_policy import (
    SANDBOX_RUNTIME_ENV_BY_KEY,
    scrub_active_service_venv_path_prepends,
    shell_path_prepend_entries,
)
from mindroom.tool_jobs.control import job_owns_execution
from mindroom.tool_system.media_transport import decode_media_result, is_media_result_envelope
from mindroom.tool_system.output_files import saved_output_envelope
from mindroom.tool_system.progress import (
    OUTPUT_WRITE_STARTED,
    note_tool_output_write,
    output_write_tracking_headers,
    report_tool_metadata,
    report_tool_progress,
    structured_result_requested,
)
from mindroom.tool_system.tool_function import (
    NATIVE_TOOL_FAILURE_METADATA,
    ToolOutcome,
    ToolReceiptText,
    ToolValue,
    note_native_tool_failure,
    tool_outcome,
)
from mindroom.workers.backend import AuxiliaryWorkerTouchError
from mindroom.workers.in_flight import acquire_worker_in_flight
from mindroom.workers.models import (
    SANDBOX_RUNNER_API_ROOT,
    WorkerHandle,
    normalize_sandbox_runner_api_root,
    worker_api_endpoint,
    worker_api_root,
)
from mindroom.workers.protocol import (
    MAX_FILE_RESPONSE_LINE,
    WORKER_PROTOCOL_VERSION,
    CancelRequest,
    ExecuteRequest,
    ExecuteResponse,
    FailureKind,
    KillShellScopeRequest,
    LeaseRequest,
    LeaseResponse,
    SaveAttachmentRequest,
    SaveAttachmentResponse,
    StdinRequest,
    StdinResponse,
    ViewFileRequest,
    ViewFileResponse,
    WorkerFailure,
    WorkerFileBatch,
)

if TYPE_CHECKING:
    import ssl

    from mindroom.credentials.manager import CredentialsManager
    from mindroom.shell.background_scope import ShellBackgroundScope
    from mindroom.tool_system.runtime_context import CallOutputStream
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget
    from mindroom.workers.backend import WorkerBackend

__all__ = [
    "EXECUTE_KEEPALIVE_SECONDS",
    "STOP_CONFIRMATION_SECONDS",
    "WorkerCallCancellation",
    "WorkerProxyClientConfig",
    "execute_worker_proxy_request",
    "post_worker_proxy_request",
    "record_proxy_response_failure_for_worker",
    "strip_primary_shell_settings",
    "to_json_compatible",
    "worker_request_headers",
]

_SANDBOX_PROXY_TOKEN_HEADER = "x-mindroom-sandbox-token"  # noqa: S105
_EXECUTE_CANCEL_TIMEOUT_SECONDS = 10.0
_SHELL_SCOPE_KILL_TIMEOUT_SECONDS = 5.0
# How long a cancelled streamed command is waited for to confirm it stopped; the runner kills it within about a second.
STOP_CONFIRMATION_SECONDS = 3.0
# The runner streams at least one line this often while a call runs; a longer silence means the runner is gone.
EXECUTE_KEEPALIVE_SECONDS = 5.0

logger = get_logger(__name__)


class _WorkerProxyResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def text(self) -> str: ...

    def raise_for_status(self) -> object: ...

    def json(self) -> object: ...


class _WorkerProxyStreamedResponse(Protocol):
    def raise_for_status(self) -> object: ...

    def read(self) -> bytes: ...

    def iter_bytes(self) -> Iterator[bytes]: ...


class _WorkerProxyClient(Protocol):
    def post(
        self,
        url: str,
        *,
        json: dict[str, object],
        headers: Mapping[str, str],
    ) -> _WorkerProxyResponse: ...

    def stream(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, object],
        headers: Mapping[str, str],
        timeout: httpx.Timeout,
    ) -> AbstractContextManager[_WorkerProxyStreamedResponse]: ...


_WorkerProxyClientFactory = Callable[..., AbstractContextManager[_WorkerProxyClient]]
_REAL_HTTPX_CLIENT = httpx.Client


@functools.lru_cache(maxsize=4)
def _cached_default_ssl_context(
    cache_key: tuple[str, int, int, int, int] | None,
) -> ssl.SSLContext:
    del cache_key
    return httpx.create_ssl_context(verify=True)


def _default_ssl_context() -> ssl.SSLContext:
    if os.environ.get("SSL_CERT_DIR"):
        return httpx.create_ssl_context(verify=True)
    ssl_cert_file = os.environ.get("SSL_CERT_FILE")
    if not ssl_cert_file:
        return _cached_default_ssl_context(None)
    try:
        stat_result = Path(ssl_cert_file).stat()
    except OSError:
        return httpx.create_ssl_context(verify=True)
    return _cached_default_ssl_context(
        (ssl_cert_file, stat_result.st_dev, stat_result.st_ino, stat_result.st_mtime_ns, stat_result.st_size),
    )


def _open_worker_http_client(
    client_factory: _WorkerProxyClientFactory,
    *,
    timeout: float,
) -> AbstractContextManager[_WorkerProxyClient]:
    if client_factory is _REAL_HTTPX_CLIENT:
        return client_factory(timeout=timeout, verify=_default_ssl_context())
    return client_factory(timeout=timeout)


@dataclass(frozen=True)
class WorkerProxyClientConfig:
    """HTTP-facing proxy settings for one sandbox proxy request."""

    proxy_url: str | None
    proxy_token: str | None
    proxy_timeout_seconds: float
    credential_lease_ttl_seconds: int
    credential_policy: Mapping[str, tuple[str, ...]]
    # The shared static runner has no credential store, so every call leases the tool's own saved settings.
    # Dedicated-worker calls lease registered tools' settings too, because the primary owns tool settings.
    lease_tool_credentials: bool


def to_json_compatible(value: object) -> object:
    """Convert arbitrary values into JSON-friendly structures."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_compatible(item) for item in value]
    return str(value)


def _json_object(value: object) -> dict[str, object] | None:
    if not isinstance(value, dict):
        return None
    return {str(key): item for key, item in value.items()}


def _typed_failure(response: _WorkerProxyResponse) -> WorkerFailure | None:
    """Return the worker's own account of a refused request, or None when the answer is not one."""
    try:
        return WorkerFailure.model_validate(response.json())
    except (ValueError, ValidationError):
        return None


def _proxy_http_error_message(response: _WorkerProxyResponse) -> str:
    failure = _typed_failure(response)
    if failure is not None:
        return failure.error
    try:
        payload = _json_object(response.json())
    except ValueError:
        payload = None
    detail = payload.get("detail") if payload is not None else None
    if detail:
        return str(detail)
    body = response.text.strip()
    if body:
        return body
    return f"Sandbox proxy request failed with status {response.status_code}."


class _WorkerHttpError(RuntimeError):
    """A worker refused a request, by HTTP error or typed failure; the message is the worker's own when it gave one."""

    def __init__(self, response: _WorkerProxyResponse) -> None:
        super().__init__(_proxy_http_error_message(response))
        self.failure = _typed_failure(response)


def _raise_for_worker_status(response: _WorkerProxyResponse) -> None:
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise _WorkerHttpError(exc.response) from exc


def worker_request_headers(
    worker_handle: WorkerHandle | None,
    *,
    config: WorkerProxyClientConfig,
) -> dict[str, str]:
    """Return the headers that authenticate a request to its worker, or to the shared runner without one."""
    token = worker_handle.auth_token if worker_handle is not None else config.proxy_token
    if token is None:
        msg = f"{SANDBOX_RUNTIME_ENV_BY_KEY['proxy_token']} must be set when sandbox proxying is enabled."
        raise RuntimeError(msg)
    return {_SANDBOX_PROXY_TOKEN_HEADER: token}


def _record_proxy_exception_for_worker(
    exc: Exception,
    *,
    worker_handle: WorkerHandle | None,
    worker_manager: WorkerBackend,
    client_factory: _WorkerProxyClientFactory,
) -> None:
    """Record one failed request against the worker unless the worker answered that the request was at fault.

    A worker that refused a request says why in a typed failure, so only that failure's kind, a timeout, or a
    connection that never got an answer decide; any other HTTP error, such as a missing route or a rejected token,
    and a malformed answer mean the worker cannot serve this primary. A connection dropped mid-answer counts only
    when the worker then fails its health probe, since stopping it ends every other command it is running.
    """
    if worker_handle is None:
        return
    if isinstance(exc, _WorkerHttpError) and exc.failure is not None:
        record_proxy_response_failure_for_worker(
            worker_handle=worker_handle,
            worker_manager=worker_manager,
            error=exc.failure.error,
            failure_kind=exc.failure.failure_kind,
        )
        return
    if _is_request_level_proxy_transport_error(exc) or (
        isinstance(exc, _DROPPED_ANSWER_ERRORS) and _worker_answers_health(worker_handle, client_factory)
    ):
        worker_manager.touch_worker(worker_handle.worker_key)
        return
    worker_manager.record_failure(
        worker_handle.worker_key,
        str(exc),
        startup_count=worker_handle.startup_count,
        incarnation=worker_handle.incarnation,
    )


_DROPPED_ANSWER_ERRORS = (httpx.RemoteProtocolError, httpx.ReadError)
_HEALTH_PROBE_TIMEOUT_SECONDS = 5.0


def _worker_answers_health(worker_handle: WorkerHandle, client_factory: _WorkerProxyClientFactory) -> bool:
    """Return whether the worker still answers its health probe after one of its answers broke off.

    Only the real HTTP client can probe; a request on any other transport counts the worker as gone.
    """
    if client_factory is not _REAL_HTTPX_CLIENT:
        return False
    server_root = worker_api_root(worker_handle).removesuffix(SANDBOX_RUNNER_API_ROOT)
    try:
        with _open_worker_http_client(client_factory, timeout=_HEALTH_PROBE_TIMEOUT_SECONDS) as client:
            return cast("httpx.Client", client).get(f"{server_root}/healthz").status_code == httpx.codes.OK
    except httpx.HTTPError:
        return False


def _is_request_level_proxy_transport_error(exc: Exception) -> bool:
    """Return whether one transport failure should not mark the worker failed."""
    if isinstance(exc, httpx.TimeoutException):
        return True
    if isinstance(exc, httpx.ConnectError):
        message = str(exc).casefold()
        return "timed out" in message or "timeout" in message
    return False


def _touch_answering_worker(worker_manager: WorkerBackend, worker_handle: WorkerHandle | None) -> None:
    if worker_handle is not None:
        with suppress(AuxiliaryWorkerTouchError):
            worker_manager.touch_worker(worker_handle.worker_key)


def record_proxy_response_failure_for_worker(
    *,
    worker_handle: WorkerHandle | None,
    worker_manager: WorkerBackend,
    error: str,
    failure_kind: FailureKind | None,
) -> None:
    """Record one failed worker answer against worker health, unless the worker reports a tool failure."""
    if worker_handle is None:
        return
    if failure_kind == "tool":
        _touch_answering_worker(worker_manager, worker_handle)
        return
    worker_manager.record_failure(
        worker_handle.worker_key,
        error,
        startup_count=worker_handle.startup_count,
        incarnation=worker_handle.incarnation,
    )


def _checked_worker_answer[Answer: ExecuteResponse | SaveAttachmentResponse | ViewFileResponse](
    data: object,
    response_model: type[Answer],
    *,
    worker_handle: WorkerHandle | None,
    worker_manager: WorkerBackend,
    operation: str,
    failure: str,
    bookkeeping: ExitStack | None = None,
) -> Answer:
    """Return one successful worker answer, recording a malformed or failed one against the worker.

    A failed answer that blames the tool does not count against the worker.
    """
    record = functools.partial(
        record_proxy_response_failure_for_worker,
        worker_handle=worker_handle,
        worker_manager=worker_manager,
    )
    record_failure = record if bookkeeping is None else functools.partial(bookkeeping.callback, record)
    try:
        answer = response_model.model_validate(data)
    except ValidationError as exc:
        error = f"Sandbox {operation} returned a malformed response: {exc.error_count()} invalid field(s)."
        record_failure(error=error, failure_kind=None)
        raise RuntimeError(error) from exc
    if answer.ok:
        return answer
    error = answer.error or failure
    record_failure(error=error, failure_kind=answer.failure_kind)
    raise RuntimeError(error)


def post_worker_proxy_request[Answer: SaveAttachmentResponse | ViewFileResponse](
    *,
    config: WorkerProxyClientConfig,
    request: SaveAttachmentRequest | ViewFileRequest,
    response_model: type[Answer],
    worker_handle: WorkerHandle | None,
    worker_manager: WorkerBackend,
    worker_operation: Literal["save-attachment", "view-file"],
    failure: str,
    client_factory: _WorkerProxyClientFactory = httpx.Client,
) -> Answer:
    """POST one worker file request and return its successful answer, recording a failed one against the worker."""
    if worker_handle is None and config.proxy_url is None:
        msg = f"{SANDBOX_RUNTIME_ENV_BY_KEY['proxy_url']} must be set when sandbox proxying is enabled."
        raise RuntimeError(msg)

    try:
        headers = worker_request_headers(worker_handle, config=config)
        request_url = (
            worker_api_endpoint(worker_handle, worker_operation)
            if worker_handle is not None
            else f"{normalize_sandbox_runner_api_root(config.proxy_url or '')}/{worker_operation}"
        )
        with _open_worker_http_client(client_factory, timeout=config.proxy_timeout_seconds) as client:
            response = client.post(request_url, json=request.model_dump(mode="json"), headers=headers)
            _raise_for_worker_status(response)
            data = response.json()
    except Exception as exc:
        _record_proxy_exception_for_worker(
            exc,
            worker_handle=worker_handle,
            worker_manager=worker_manager,
            client_factory=client_factory,
        )
        raise
    return _checked_worker_answer(
        data,
        response_model,
        worker_handle=worker_handle,
        worker_manager=worker_manager,
        operation=worker_operation,
        failure=failure,
    )


class WorkerCallCancellation:
    """Stop a worker call its caller stopped waiting for, or keep it from being dispatched."""

    def __init__(self, *, separate_runner_completion: bool = False) -> None:
        self.request_id = secrets.token_hex(16)
        self._lock = threading.Lock()
        self._cancelled = False
        self._stop: Callable[[], None] | None = None
        self._runner_settled = Future[None]() if separate_runner_completion else None

    def _arm(self, stop: Callable[[], None]) -> None:
        """Keep the runner stop request until it is needed; refuse to dispatch an abandoned call."""
        with self._lock:
            if self._cancelled:
                raise asyncio.CancelledError
            self._stop = stop

    @property
    def cancelled(self) -> bool:
        """Whether the caller stopped waiting for the call."""
        with self._lock:
            return self._cancelled

    def cancel(self) -> bool:
        """Ask the runner to stop the call in the background; return True if cancelled before dispatch."""
        with self._lock:
            if self._cancelled:
                return self._stop is None
            self._cancelled = True
            stop = self._stop
        if stop is not None:
            threading.Thread(target=stop, name="mindroom-worker-cancel", daemon=True).start()
            return False
        return True

    def runner_completion_after_cancel(self) -> asyncio.Future[None] | None:
        """Fence dispatch now; if already armed, keep ownership through runner settlement."""
        assert self._runner_settled is not None
        return None if self.cancel() else asyncio.wrap_future(self._runner_settled)


def _post_execute_cancel(
    client_factory: _WorkerProxyClientFactory,
    url: str,
    headers: dict[str, str],
    request_id: str,
) -> None:
    """Ask the runner to stop one execute request the primary no longer waits for."""
    try:
        with _open_worker_http_client(client_factory, timeout=_EXECUTE_CANCEL_TIMEOUT_SECONDS) as client:
            request = CancelRequest(protocol=WORKER_PROTOCOL_VERSION, request_id=request_id)
            client.post(url, json=request.model_dump(mode="json"), headers=headers).raise_for_status()
    except Exception:
        # Best effort: the call was already abandoned, and the runner's own timeouts still apply.
        logger.warning("worker_execute_cancel_failed", url=url, exc_info=True)


def _post_kill_shell_scope(
    client_factory: _WorkerProxyClientFactory,
    url: str,
    headers: dict[str, str],
    shell_scope_id: str,
) -> None:
    """Ask the runner to stop every auto-backgrounded shell process owned by one turn scope."""
    try:
        with _open_worker_http_client(client_factory, timeout=_SHELL_SCOPE_KILL_TIMEOUT_SECONDS) as client:
            request = KillShellScopeRequest(protocol=WORKER_PROTOCOL_VERSION, shell_scope_id=shell_scope_id)
            client.post(url, json=request.model_dump(mode="json"), headers=headers).raise_for_status()
    except Exception:
        logger.warning("worker_shell_scope_kill_failed", url=url, shell_scope_id=shell_scope_id, exc_info=True)


async def _post_execute_stdin(
    post: Callable[..., _WorkerProxyResponse],
    failing: list[int],
    seq: int,
    data: str,
    eof: bool,
) -> bool:
    """Write one chunk to the stdin of a streamed call's command, and return whether its stdin takes more.

    ``post`` sends through the call's own client, which keeps one connection for the chunks. Only the runner's
    answer says that stdin is closed. TimeoutError says the chunk is to be sent again, which writes it once: the
    command has not read what it was sent, or the request or its answer was lost on the way. A call that ended
    closed its client, and the chunk sent again finds no call to write to. ``failing`` holds the chunk that failed
    last and how often, to log one that fails again.
    """
    request = StdinRequest(protocol=WORKER_PROTOCOL_VERSION, seq=seq, b=data, eof=eof)
    try:
        response = await asyncio.to_thread(post, json=request.model_dump(mode="json"))
        # A 408 or 429 passes, as a 5xx does, so that chunk is sent again too; any other 4xx is a refusal.
        passing = response.status_code in (httpx.codes.REQUEST_TIMEOUT, httpx.codes.TOO_MANY_REQUESTS)
        if not (refused := httpx.codes.is_client_error(response.status_code) and not passing):
            response.raise_for_status()
    except (httpx.HTTPError, RuntimeError) as exc:
        failing[:] = [seq, failing[1] + 1 if failing[0] == seq else 1]
        if failing[1] == 2:
            logger.warning("worker_stdin_chunk_not_written", seq=seq, error=repr(exc))
        raise TimeoutError from None
    if refused:
        raise ValueError(_proxy_http_error_message(response))
    return StdinResponse.model_validate(response.json()).open


def _ndjson_lines(chunks: Iterator[bytes], *, max_line: int | None = None) -> Iterator[str]:
    """Split a streamed body on newlines alone, since JSON text may hold other Unicode line separators."""
    pending = bytearray()
    for chunk in chunks:
        start = 0
        while (end := chunk.find(b"\n", start)) != -1:
            if max_line is not None and len(pending) + end - start > max_line:
                msg = "Worker file response exceeded its wire limit."
                raise ValueError(msg)
            pending += chunk[start:end]
            yield pending.decode("utf-8")
            pending = bytearray()
            start = end + 1
        if max_line is not None and len(pending) + len(chunk) - start > max_line:
            msg = "Worker file response exceeded its wire limit."
            raise ValueError(msg)
        pending += chunk[start:]
    if pending:
        yield pending.decode("utf-8")


def _read_execute_stream(
    response: _WorkerProxyStreamedResponse,
    *,
    deadline: float | None,
    cancellation: WorkerCallCancellation | None,
    on_frame: Callable[[dict[str, object]], None] | None = None,
    max_line: int | None = None,
) -> dict[str, object] | None:
    """Relay a call's progress until its result line; None when that line is not a JSON object.

    Dropping the stream stops the call at the runner, so a cancelled call stops reading at its next line.
    ``on_frame`` takes each frame of a streamed command (a line with ``t``) as it arrives, and reads no further
    until it returns. A cancelled streamed command is read a little longer for its exit, which says the stop took
    effect; its output is dropped meanwhile.
    """
    stop_reading: float | None = None
    # Time spent handing frames to a slow reader is not time waited for the runner.
    handed_on = 0.0
    for line in _ndjson_lines(response.iter_bytes(), max_line=max_line):
        if not line:
            continue
        frame = _json_object(json.loads(line))
        if frame is None or ("progress" not in frame and "t" not in frame and frame.get("keepalive") is not True):
            return frame
        if cancellation is not None and cancellation.cancelled:
            stop_reading = stop_reading or time.monotonic() + STOP_CONFIRMATION_SECONDS
            if on_frame is None or time.monotonic() >= stop_reading:
                raise asyncio.CancelledError
            if frame.get("t") != "exit":
                continue
            on_frame(frame)
            raise asyncio.CancelledError
        if deadline is not None and time.monotonic() - handed_on >= deadline:
            msg = "Worker call exceeded its time limit."
            raise httpx.ReadTimeout(msg)
        if "progress" in frame:
            report_tool_progress(str(frame["progress"]))
        elif "t" in frame and on_frame is not None:
            started = time.monotonic()
            on_frame(frame)
            handed_on += time.monotonic() - started
    msg = "Sandbox proxy stream ended without a result."
    raise RuntimeError(msg)


def _arm_cancellation_and_stdin(
    cancellation: WorkerCallCancellation | None,
    *,
    client: _WorkerProxyClient,
    client_factory: _WorkerProxyClientFactory,
    worker_handle: WorkerHandle | None,
    runner_api_root: str,
    headers: dict[str, str],
    stream: CallOutputStream | None,
) -> dict[str, object]:
    if cancellation is None:
        return {}
    cancel_url = (
        worker_api_endpoint(worker_handle, "execute-cancel")
        if worker_handle is not None
        else f"{runner_api_root}/execute/cancel"
    )
    # Arm before leasing credentials, so an abandoned call leases none.
    cancellation._arm(
        functools.partial(_post_execute_cancel, client_factory, cancel_url, headers, cancellation.request_id),
    )
    if stream is not None:
        stdin_url = f"{cancel_url.removesuffix('/cancel')}/{cancellation.request_id}/stdin"
        post_stdin = functools.partial(client.post, stdin_url, headers=headers)
        stream.write_stdin = functools.partial(_post_execute_stdin, post_stdin, [-1, 0])
    return {"request_id": cancellation.request_id}


def _track_shell_scope_remote(
    shell_scope: ShellBackgroundScope | None,
    *,
    client_factory: _WorkerProxyClientFactory,
    worker_handle: WorkerHandle | None,
    runner_api_root: str,
    headers: dict[str, str],
) -> str | None:
    if shell_scope is None:
        return None
    kill_url = (
        worker_api_endpoint(worker_handle, "shell-scope-kill")
        if worker_handle is not None
        else f"{runner_api_root}/execute/shell-scope/kill"
    )
    shell_scope.track_remote_start(
        kill_url,
        functools.partial(_post_kill_shell_scope, client_factory, kill_url, headers, shell_scope.scope_id),
    )
    return kill_url


def _finish_shell_scope_remote(
    shell_scope: ShellBackgroundScope | None,
    tracked_kill_url: str | None,
    *,
    backgrounded: bool,
    in_flight_release: Callable[[], None] | None,
) -> None:
    lease_adopted = False
    try:
        if shell_scope is not None and tracked_kill_url is not None:
            lease_adopted = shell_scope.track_remote_end(
                tracked_kill_url,
                backgrounded=backgrounded,
                release_lease=in_flight_release,
            )
    finally:
        if in_flight_release is not None and not lease_adopted:
            in_flight_release()


def _stream_execute_response(
    client: _WorkerProxyClient,
    *,
    execute_url: str,
    payload: dict[str, object],
    headers: dict[str, str],
    timeout: httpx.Timeout,
    deadline: float | None,
    cancellation: WorkerCallCancellation | None,
    on_frame: Callable[[dict[str, object]], None] | None,
) -> dict[str, object] | None:
    # Once sent, only the tool's own well-formed word says the call never started.
    report_tool_metadata(not_started=False)
    with client.stream("POST", execute_url, json=payload, headers=headers, timeout=timeout) as response:
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            response.read()
            refusal = _WorkerHttpError(exc.response)
            # The worker's own refusal of the request; any other error may hide a call that ran.
            refused = refusal.failure is not None and refusal.failure.failure_kind == "tool"
            report_tool_metadata(not_started=refused)
            raise refusal from exc
        return _read_execute_stream(
            response,
            deadline=deadline,
            cancellation=cancellation,
            on_frame=on_frame,
            max_line=MAX_FILE_RESPONSE_LINE if payload.get("files") is not None else None,
        )


def _worker_error_outcome(result: object, *, counts_as_tool_failure: bool = True) -> ToolOutcome:
    """Reconstruct a failed ``ToolOutcome`` from a worker's ``ExecuteResponse(is_error=True)`` payload."""
    decoded = decode_media_result(result) if is_media_result_envelope(result) else result
    value = decoded if isinstance(decoded, ToolValue) else ToolValue(content=str(decoded))
    return tool_outcome(
        value,
        is_error=True,
        counts_as_tool_failure=counts_as_tool_failure,
        saved_output=saved_output_envelope(decoded),
    )


def execute_worker_proxy_request(
    *,
    config: WorkerProxyClientConfig,
    request: ExecuteRequest,
    credentials_manager: CredentialsManager | None,
    worker_target: ResolvedWorkerTarget | None,
    worker_handle: WorkerHandle | None,
    worker_manager: WorkerBackend,
    client_factory: _WorkerProxyClientFactory = httpx.Client,
    primary_built_service: Callable[[str], bool] | None = None,
    worker_grantable_credentials: frozenset[str] | None = None,
    cancellation: WorkerCallCancellation | None = None,
    stream: CallOutputStream | None = None,
    on_frame: Callable[[dict[str, object]], None] | None = None,
    shell_scope: ShellBackgroundScope | None = None,
    on_files: Callable[[WorkerFileBatch], None] | None = None,
) -> object:
    """Execute one tool call through the sandbox proxy or selected dedicated worker.

    ``primary_built_service`` names leased services whose settings live in primary stores.
    ``worker_grantable_credentials`` names shared services a scoped call may lease.
    ``cancellation`` lets the caller stop the call at the runner once it stops waiting for it.
    ``stream`` is given the way to the stdin of a call's streamed command, whose frames ``on_frame`` takes.
    ``shell_scope`` binds turn-scoped auto-backgrounding and remote cleanup for non-streamed shell calls.
    """
    if worker_handle is None and config.proxy_url is None:
        msg = f"{SANDBOX_RUNTIME_ENV_BY_KEY['proxy_url']} must be set when sandbox proxying is enabled."
        raise RuntimeError(msg)

    in_flight_release: Callable[[], None] | None = None
    tracked_kill_url: str | None = None
    runner_settled = cancellation._runner_settled if cancellation is not None else None
    bookkeeping = ExitStack() if runner_settled is not None else None
    # Treat any failed or cancelled /execute as possibly backgrounded; only a decoded shell_backgrounded=False skips kill.
    maybe_backgrounded = True
    try:
        try:
            headers = worker_request_headers(worker_handle, config=config) | output_write_tracking_headers()
            runner_api_root = normalize_sandbox_runner_api_root(config.proxy_url or "")
            execute_url = (
                worker_api_endpoint(worker_handle, "execute")
                if worker_handle is not None
                else f"{runner_api_root}/execute"
            )
            lease_url = (
                worker_api_endpoint(worker_handle, "leases")
                if worker_handle is not None
                else f"{runner_api_root}/leases"
            )
            with _open_worker_http_client(client_factory, timeout=config.proxy_timeout_seconds) as client:
                run_as_job = job_owns_execution()
                sent: dict[str, object] = {
                    "run_as_job": run_as_job,
                    "structured_result": structured_result_requested() or request.files is not None,
                    **({"shell_scope_id": shell_scope.scope_id} if shell_scope is not None else {}),
                    **_arm_cancellation_and_stdin(
                        cancellation,
                        client=client,
                        client_factory=client_factory,
                        worker_handle=worker_handle,
                        runner_api_root=runner_api_root,
                        headers=headers,
                        stream=stream,
                    ),
                }
                if (
                    lease_id := _create_credential_lease(
                        client,
                        config=config,
                        lease_url=lease_url,
                        headers=headers,
                        credentials_manager=credentials_manager,
                        tool_name=request.tool_name,
                        function_name=request.function_name,
                        worker_target=worker_target,
                        primary_built_service=primary_built_service,
                        worker_grantable_credentials=worker_grantable_credentials,
                    )
                ) is not None:
                    sent["lease_id"] = lease_id
                payload = request.model_copy(update=sent).model_dump(mode="json")
                # A scoped call auto-backgrounds at 120s even inside a subagent job, so only unscoped job calls are unbounded.
                deadline = (
                    None if (run_as_job and shell_scope is None) else time.monotonic() + config.proxy_timeout_seconds
                )
                # The read timeout spans worker preparation before the first line and every gap between keep-alives.
                timeout = httpx.Timeout(
                    config.proxy_timeout_seconds,
                    read=max(config.proxy_timeout_seconds, 3 * EXECUTE_KEEPALIVE_SECONDS),
                )
                if worker_handle is not None:
                    in_flight_release = acquire_worker_in_flight(worker_manager, worker_handle.worker_key)
                tracked_kill_url = _track_shell_scope_remote(
                    shell_scope,
                    client_factory=client_factory,
                    worker_handle=worker_handle,
                    runner_api_root=runner_api_root,
                    headers=headers,
                )
                data = _stream_execute_response(
                    client,
                    execute_url=execute_url,
                    payload=payload,
                    headers=headers,
                    timeout=timeout,
                    deadline=deadline,
                    cancellation=cancellation,
                    on_frame=on_frame,
                )
        except Exception as exc:
            note_tool_output_write()  # A lost response cannot prove that no output was written.
            record = (
                _record_proxy_exception_for_worker
                if bookkeeping is None
                else functools.partial(bookkeeping.callback, _record_proxy_exception_for_worker)
            )
            record(
                exc,
                worker_handle=worker_handle,
                worker_manager=worker_manager,
                client_factory=client_factory,
            )
            raise
        finally:
            if stream is not None:
                # The client that reached the command's stdin is closed.
                stream.write_stdin = None

        answer = _checked_execute_answer(
            data,
            worker_handle=worker_handle,
            worker_manager=worker_manager,
            bookkeeping=bookkeeping,
        )
        maybe_backgrounded = answer.shell_backgrounded
    finally:
        with bookkeeping or nullcontext():
            try:
                _finish_shell_scope_remote(
                    shell_scope,
                    tracked_kill_url,
                    backgrounded=maybe_backgrounded,
                    in_flight_release=in_flight_release,
                )
            finally:
                # Scratch API bookkeeping stays on the lease-owning thread, but no longer owns a runner request.
                if runner_settled is not None:
                    runner_settled.set_result(None)
    _touch_answering_worker(worker_manager, worker_handle)
    if (
        request.files is not None
        and not answer.is_error
        and (failure := _deliver_command_files(answer, on_files, cancellation)) is not None
    ):
        return failure
    if answer.shell_backgrounded and not answer.is_error and isinstance(answer.result, str):
        return ToolReceiptText(answer.result)
    return (
        _worker_error_outcome(answer.result, counts_as_tool_failure=answer.counts_as_tool_failure)
        if answer.is_error
        else answer.result
    )


def _deliver_command_files(
    answer: ExecuteResponse,
    on_files: Callable[[WorkerFileBatch], None] | None,
    cancellation: WorkerCallCancellation | None,
) -> ToolOutcome | None:
    if cancellation is not None and cancellation.cancelled:
        raise asyncio.CancelledError
    detail = "Worker did not return a completed file transfer."
    if answer.files is not None and on_files is not None and not answer.shell_backgrounded:
        try:
            on_files(answer.files)
        except OSError:
            detail = "Workspace access or permission changed."
        except ValueError as exc:
            detail = str(exc)
        else:
            return None
    return ToolOutcome(content=f"Command ended, but file transfer failed: {detail}", is_error=True)


def _checked_execute_answer(
    data: object,
    *,
    worker_handle: WorkerHandle | None,
    worker_manager: WorkerBackend,
    bookkeeping: ExitStack | None,
) -> ExecuteResponse:
    try:
        answer = _checked_worker_answer(
            data,
            ExecuteResponse,
            worker_handle=worker_handle,
            worker_manager=worker_manager,
            operation="execute",
            failure="Sandbox execution failed.",
            bookkeeping=bookkeeping,
        )
    except Exception:
        note_tool_output_write()
        raise
    metadata = dict(answer.metadata or {})
    if metadata.pop(OUTPUT_WRITE_STARTED, None) is not False:
        # An older worker reports no proof; treat its output as a possible write.
        note_tool_output_write()
    if metadata.pop(NATIVE_TOOL_FAILURE_METADATA, None) is True:
        note_native_tool_failure()
    report_tool_metadata(**metadata)
    return answer


def _create_credential_lease(
    client: _WorkerProxyClient,
    *,
    config: WorkerProxyClientConfig,
    lease_url: str,
    headers: Mapping[str, str],
    credentials_manager: CredentialsManager | None,
    tool_name: str,
    function_name: str,
    worker_target: ResolvedWorkerTarget | None,
    primary_built_service: Callable[[str], bool] | None,
    worker_grantable_credentials: frozenset[str] | None,
) -> str | None:
    credential_overrides = _collect_credential_overrides(
        tool_name,
        function_name,
        config=config,
        credentials_manager=credentials_manager,
        worker_target=worker_target,
        primary_built_service=primary_built_service,
        worker_grantable_credentials=worker_grantable_credentials,
    )
    if not credential_overrides:
        return None

    lease_request = LeaseRequest(
        protocol=WORKER_PROTOCOL_VERSION,
        tool_name=tool_name,
        function_name=function_name,
        credential_overrides=cast("dict[str, Any]", to_json_compatible(credential_overrides)),
        ttl_seconds=config.credential_lease_ttl_seconds,
    )
    response = client.post(lease_url, json=lease_request.model_dump(mode="json"), headers=headers)
    _raise_for_worker_status(response)
    if _typed_failure(response) is not None:
        # The worker refused the lease in its own words, which decide whether the worker is at fault.
        raise _WorkerHttpError(response)
    try:
        return LeaseResponse.model_validate(response.json()).lease_id
    except (ValueError, ValidationError) as exc:
        msg = "Sandbox proxy lease response is malformed."
        raise RuntimeError(msg) from exc


def strip_primary_shell_settings(tool_name: str, overrides: dict[str, object]) -> None:
    """Keep primary-only shell settings out of worker requests and leases."""
    if tool_name != "shell":
        return
    # The primary already checked the authored filter against the public function.
    # The runner only executes the authorized leaf, including worker commands lowered to ordinary shell.
    overrides.pop("include_tools", None)
    overrides.pop("exclude_tools", None)
    overrides.pop("local_sandbox", None)
    overrides.pop("local_sandbox_network", None)
    if not isinstance(configured := overrides.get("shell_path_prepend"), str):
        return

    changed = False
    cleaned: list[str] = []
    for entry in shell_path_prepend_entries(configured):
        current = entry
        while current:
            parts = tuple(part for part in current.split(os.pathsep) if part)
            kept = scrub_active_service_venv_path_prepends(parts)
            if kept == parts:
                cleaned.append(current)
                break
            changed = True
            # The runner trims each comma-delimited entry, which can expose another venv bin.
            current = os.pathsep.join(kept).strip()
    if changed:
        # Keep an empty override explicit so the runner does not fall back to another setting.
        overrides["shell_path_prepend"] = ", ".join(cleaned)


def _collect_credential_overrides(
    tool_name: str,
    function_name: str,
    *,
    config: WorkerProxyClientConfig,
    credentials_manager: CredentialsManager | None,
    worker_target: ResolvedWorkerTarget | None,
    primary_built_service: Callable[[str], bool] | None,
    worker_grantable_credentials: frozenset[str] | None,
) -> dict[str, object]:
    if credentials_manager is None:
        return {}
    # Scoped and unscoped calls lease the called tool's settings, which the primary owns,
    # so dedicated workers never need the credential encryption key to read them.
    lease_tool_settings = primary_built_service is not None and primary_built_service(tool_name)
    services = _credential_services_for_call(
        tool_name,
        function_name,
        config=config,
        lease_tool_settings=lease_tool_settings,
    )
    if not services:
        return {}

    merged_overrides: dict[str, object] = {}
    for service in services:
        if not credential_service_policy(service, None).leasable:
            continue

        credentials = load_scoped_credentials(
            service,
            credentials_manager=credentials_manager,
            worker_target=worker_target,
            allowed_shared_services=worker_grantable_credentials,
            primary_built_tool=primary_built_service is not None and primary_built_service(service),
        )
        if isinstance(credentials, Mapping):
            merged_overrides.update(_filter_internal_credential_keys(credentials))
    strip_primary_shell_settings(tool_name, merged_overrides)
    return merged_overrides


def _credential_services_for_call(
    tool_name: str,
    function_name: str,
    *,
    config: WorkerProxyClientConfig,
    lease_tool_settings: bool,
) -> list[str]:
    selectors = ("*", tool_name, f"{tool_name}.{function_name}")
    services: list[str] = [tool_name] if config.lease_tool_credentials or lease_tool_settings else []
    for selector in selectors:
        for service in config.credential_policy.get(selector, ()):
            if service not in services:
                services.append(service)
    return services


def _filter_internal_credential_keys(credentials: Mapping[str, object]) -> dict[str, object]:
    return {str(key): value for key, value in credentials.items() if not str(key).startswith("_")}
