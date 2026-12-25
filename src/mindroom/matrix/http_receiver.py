"""Deployment-wide admission and dispatch for authenticated Matrix HTTP requests."""
# These exceptions take closed protocol codes, not interpolated messages.
# ruff: noqa: EM101

from __future__ import annotations

import asyncio
import base64
import time
from collections import Counter, OrderedDict, defaultdict
from contextvars import Context
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import nio

from mindroom.logging_config import get_logger
from mindroom.matrix.authenticated_user import AuthenticatedMatrixUser, MatrixDeviceAddress
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.http_asgi import invoke_client_api_asgi, is_secret_answer_path
from mindroom.matrix.http_media import download_encrypted_http_body, upload_encrypted_http_body
from mindroom.matrix.http_protocol import (
    ERROR_CODES,
    HTTP_HELLO_REQUEST_TYPE,
    HTTP_HELLO_RESPONSE_TYPE,
    HTTP_REQUEST_TYPE,
    HTTP_RESPONSE_TYPE,
    MAX_ENVELOPE_JSON_BYTES,
    MAX_INLINE_BODY_BYTES,
    MAX_MXC_BODY_BYTES,
    MAX_TIMEOUT_MS,
    MXC_IO_MAX_TIMEOUT_MS,
    HttpCapabilities,
    HttpHelloRequest,
    HttpHelloResponse,
    HttpMatrixError,
    HttpMatrixRequest,
    HttpMatrixResponse,
    HttpProtocolError,
    encoded_json_size,
    now_ms,
    request_id_from_content,
    validate_http_path,
)
from mindroom.matrix.joined_members import read_joined_room
from mindroom.matrix.media import cached_homeserver_max_upload_size, homeserver_max_upload_size
from mindroom.matrix.olm_to_device import (
    ToDeviceAdmission,
    ToDeviceDroppedError,
    authenticated_sender_matches,
    pinned_authenticated_sender,
    send_encrypted_to_device,
)
from mindroom.matrix_openid import is_eligible_local_matrix_user

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from starlette.types import ASGIApp

    from mindroom.constants import RuntimePaths

__all__ = ["MatrixHttpReceiver", "MatrixHttpTarget"]

logger = get_logger(__name__)
_BODY_BUDGET = 32 * 1024 * 1024
_MXC_TIMEOUT_SECONDS = MXC_IO_MAX_TIMEOUT_MS / 1000
_NOTICE_INTERVAL = 2.0
_RETRY_AFTER_MS = int(_NOTICE_INTERVAL * 1000)
_NOTICE_CONCURRENCY = 8
_RATE_USERS = 1024
_SUMMARY_INTERVAL = 30.0
_WARNING_REASONS = frozenset({"timeout", "internal_error", "delivery_failed", "refusal_delivery_failed"})
_OBSERVED_REASONS = (
    ERROR_CODES
    | _WARNING_REASONS
    | {
        "duplicate_in_flight",
        "rate_limited_global",
        "rate_limited_user_inflight",
        "rate_limited_global_users",
        "rate_limited_user_window",
        "sender_device_changed",
        "cancelled",
    }
)
type _Key = tuple[str, str, str]
type _StartTask = Callable[[Coroutine[object, object, None]], asyncio.Task[None]]
type _Kind = Literal["hello", "request"]
type _Stage = Literal["reserve", "drop", "dispatch", "delivery", "refusal_delivery"]


def _elapsed_bucket(received_at: float | None) -> str:
    if received_at is None:
        return "n/a"
    elapsed = time.monotonic() - received_at
    for upper, bucket in ((1, "<1s"), (5, "1-5s"), (15, "5-15s")):
        if elapsed < upper:
            return bucket
    return ">=15s"


def _hello_admission() -> ToDeviceAdmission[str]:
    return ToDeviceAdmission(
        window_seconds=10.0,
        max_in_flight=16,
        max_user_in_flight=4,
        max_user_requests=16,
        max_rate_users=_RATE_USERS,
    )


@dataclass
class MatrixHttpTarget:
    """One API target and its shared limits, owned by the orchestrator's serving event loop."""

    asgi_app: ASGIApp
    boot_epoch: str
    hello_admission: ToDeviceAdmission[str] = field(default_factory=_hello_admission, init=False)
    fallback_hello_admission: ToDeviceAdmission[str] = field(default_factory=_hello_admission, init=False)
    request_admission: ToDeviceAdmission[str] = field(
        default_factory=lambda: ToDeviceAdmission(
            window_seconds=80.0,
            max_in_flight=32,
            max_user_in_flight=6,
            max_user_requests=120,
            max_rate_users=_RATE_USERS,
        ),
        init=False,
    )
    closing: bool = field(default=False, init=False)
    _bytes: int = field(default=0, init=False)
    _tasks: set[asyncio.Task[None]] = field(default_factory=set, init=False)
    _notices: int = field(default=0, init=False)
    _notice_times: OrderedDict[tuple[str, str], float] = field(default_factory=OrderedDict, init=False)
    _failures: defaultdict[tuple[_Kind, _Stage, str], Counter[str]] = field(
        default_factory=lambda: defaultdict(Counter),
        init=False,
    )
    _summary_timer: asyncio.TimerHandle | None = field(default=None, init=False)

    def _record_failure(self, kind: _Kind, stage: _Stage, reason: str, received_at: float | None = None) -> None:
        # Drop exceptions accept arbitrary strings; never retain one as a label.
        label = reason if reason in _OBSERVED_REASONS else "other"
        self._failures[kind, stage, label][_elapsed_bucket(received_at)] += 1
        if self._summary_timer is None and not self.closing:
            self._summary_timer = asyncio.get_running_loop().call_later(
                _SUMMARY_INTERVAL,
                self._flush_failure_summary,
                context=Context(),
            )

    def _flush_failure_summary(self) -> None:
        if self._summary_timer is not None:
            self._summary_timer.cancel()
            self._summary_timer = None
        if not self._failures:
            return
        log = logger.warning if any(reason in _WARNING_REASONS for _, _, reason in self._failures) else logger.info
        outcomes = [
            {
                "kind": kind,
                "stage": stage,
                "reason": reason,
                "count": buckets.total(),
                "elapsed_buckets": dict(buckets),
            }
            for (kind, stage, reason), buckets in sorted(self._failures.items())
        ]
        self._failures.clear()
        # A shutdown caller can also carry bound request context.
        Context().run(log, "matrix_http_failure_summary", outcomes=outcomes)

    def _try_reserve_bytes(self, size: int) -> bool:
        """Reserve bytes without yielding; every caller shares the same event loop."""
        if self._bytes + size > _BODY_BUDGET:
            return False
        self._bytes += size
        return True

    def _release_bytes(self, size: int) -> None:
        """Release a handler's reservations, including on failure and cancellation."""
        self._bytes -= size

    def send_notice(
        self,
        key: _Key,
        send: Callable[[], Coroutine[object, object, None]],
        *,
        start_task: _StartTask,
    ) -> None:
        """Bound refusals deployment-wide while the sending bot owns each task's lifetime."""
        now = time.monotonic()
        while self._notice_times and next(iter(self._notice_times.values())) <= now - _NOTICE_INTERVAL:
            self._notice_times.popitem(last=False)
        peer = key[:2]
        if (
            self.closing
            or self._notices >= _NOTICE_CONCURRENCY
            or peer in self._notice_times
            or len(self._notice_times) >= _RATE_USERS
        ):
            return
        self._notice_times[peer] = now
        task = start_task(send())
        self._tasks.add(task)
        self._notices += 1

        def finished(done: asyncio.Task[None]) -> None:
            self._notices -= 1
            self._tasks.discard(done)
            exc = None if done.cancelled() else done.exception()
            if isinstance(exc, ToDeviceDroppedError):
                self._record_failure("request", "drop", exc.reason, now)
            elif exc is not None:
                Context().run(logger.debug, "matrix_http_refusal_delivery_failed", error_type=type(exc).__name__)
                self._record_failure("request", "refusal_delivery", "refusal_delivery_failed", now)

        task.add_done_callback(finished)

    async def drain(self, timeout_seconds: float = 5.0, *, stop_grace: asyncio.Event | None = None) -> None:
        """Close admission, then cancel and join any work left when grace ends or is interrupted."""
        self.closing = True
        try:
            await self._drain_tasks(timeout_seconds, stop_grace)
        finally:
            self._flush_failure_summary()

    async def _drain_tasks(self, timeout_seconds: float, stop_grace: asyncio.Event | None) -> None:
        pending = self._tasks.copy()
        if not pending:
            return
        joined = asyncio.gather(*pending, return_exceptions=True)
        interrupt = asyncio.create_task(stop_grace.wait()) if stop_grace is not None else None
        waiters = (joined,) if interrupt is None else (joined, interrupt)
        try:
            await asyncio.wait(waiters, timeout=timeout_seconds, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if interrupt is not None:
                interrupt.cancel()
            # Keep ownership of the snapshot even if the grace wait itself is cancelled.
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)


@dataclass(frozen=True, kw_only=True)
class MatrixHttpReceiver:
    """One bot's volatile ingress to the deployment-wide HTTP target."""

    client: nio.AsyncClient
    runtime_paths: RuntimePaths
    is_steward: Callable[[str], bool]
    answers_in_room: Callable[[str], bool]
    target_getter: Callable[[], MatrixHttpTarget | None]
    start_task: _StartTask

    def receive(self, event: nio.AuthenticatedToDeviceEvent) -> asyncio.Task[None] | None:  # noqa: C901 - trust checks precede scheduling
        """Admit an authenticated local event and schedule it on this bot's task owner."""
        if (
            not isinstance(event, nio.AuthenticatedToDeviceEvent)
            or event.type not in {HTTP_REQUEST_TYPE, HTTP_HELLO_REQUEST_TYPE}
            or not is_eligible_local_matrix_user(event.sender, self.runtime_paths)
        ):
            return None
        if (target := self.target_getter()) is None or target.closing:
            return None
        pin = pinned_authenticated_sender(self.client, event, PinnedMatrixDevice)
        raw = event.source.get("content")
        request_id = request_id_from_content(raw)
        if pin is None or request_id is None:
            return None
        hello = None
        if event.type == HTTP_HELLO_REQUEST_TYPE and (hello := self._hello_for_admission(raw)) is None:
            return None
        kind: _Kind = "hello" if hello is not None else "request"
        admission = target.hello_admission if hello is not None else target.request_admission
        # Bind once: a slow fallback must never hold the steward's slot, even if the election changes.
        if hello is not None and hello.scope == "room" and not self.is_steward(hello.room_id):
            admission = target.fallback_hello_admission
        key = (pin.user_id, pin.device_id, request_id)
        if (reason := admission.reserve(key, pin)) is not None:
            duplicate = reason in {"duplicate_in_flight", "duplicate_expired"}
            if admission is not target.fallback_hello_admission or not duplicate:
                target._record_failure(kind, "reserve", reason)
            if hello is None and reason != "duplicate_in_flight":
                code = (
                    "overloaded" if reason in {"rate_limited_global", "rate_limited_user_inflight"} else "rate_limited"
                )
                self._notice(event, pin, target, key, code)
            return None

        slot = admission.active[key]
        received = (slot[0] - admission.window_seconds, now_ms())

        async def respond(pin: PinnedMatrixDevice) -> None:
            if target.closing:
                return
            self._check_sender(event, pin)
            if hello is not None:
                await self._hello(event, pin, target, hello, admission)
            else:
                await self._request(event, pin, target, key, received)

        def on_error(exc: Exception, received_at: float) -> None:
            Context().run(logger.debug, "matrix_http_delivery_failed", error_type=type(exc).__name__)
            target._record_failure(kind, "delivery", "delivery_failed", received_at)

        task = self.start_task(
            admission.run_admitted(
                key,
                respond,
                on_drop=lambda reason, received: target._record_failure(kind, "drop", reason, received),
                on_error=on_error,
            ),
        )
        target._tasks.add(task)

        def finished(done: asyncio.Task[None]) -> None:
            # Also release if cancelled before run_admitted entered, without touching a reused key.
            if admission.active.get(key) is slot:
                del admission.active[key]
            target._tasks.discard(done)

        task.add_done_callback(finished)
        return task

    def _check_sender(self, event: nio.AuthenticatedToDeviceEvent, pin: PinnedMatrixDevice) -> None:
        if not authenticated_sender_matches(self.client, event, pin):
            raise ToDeviceDroppedError(reason="sender_device_changed")

    def _answers_hello(self, request: HttpHelloRequest) -> bool:
        return request.scope == "agent" or self.answers_in_room(request.room_id)

    def _hello_for_admission(self, raw: object) -> HttpHelloRequest | None:
        try:
            request = HttpHelloRequest.from_content(raw)
        except HttpProtocolError:
            return None
        return request if self._answers_hello(request) else None

    async def _hello(
        self,
        event: nio.AuthenticatedToDeviceEvent,
        pin: PinnedMatrixDevice,
        target: MatrixHttpTarget,
        request: HttpHelloRequest,
        admission: ToDeviceAdmission[str],
    ) -> None:
        if not self._answers_hello(request):
            return
        room = await read_joined_room(self.client, request.room_id)
        self._check_sender(event, pin)
        if room is None or not {pin.user_id, self.client.user_id}.issubset(room.users):
            return
        # Discover an advertised cap on first contact without making hello depend on the media endpoint.
        try:
            async with asyncio.timeout(1):
                limit = await homeserver_max_upload_size(self.client)
        except TimeoutError:
            limit = None
        if target.closing or not self._answers_hello(request):
            return
        cap = _media_limit(limit)
        response = HttpHelloResponse(
            request_id=request.request_id,
            epoch=target.boot_epoch,
            server_time_ms=now_ms(),
            capabilities=HttpCapabilities(
                http=True,
                mxc=cap > 0,
                max_inline_bytes=MAX_INLINE_BODY_BYTES,
                max_envelope_json_bytes=MAX_ENVELOPE_JSON_BYTES,
                max_mxc_bytes=cap,
                max_timeout_ms=MAX_TIMEOUT_MS,
            ),
        )
        self._check_sender(event, pin)
        await send_encrypted_to_device(
            self.client,
            pin,
            event_type=HTTP_HELLO_RESPONSE_TYPE,
            content=response.to_content(),
        )
        if admission is target.fallback_hello_admission:
            # Other bots' syncs can deliver the same probe after this reservation is released.
            admission.suppress_duplicates(
                request.request_id,
                pin,
                limit=admission.max_rate_users * admission.max_user_requests,
            )

    async def _request(
        self,
        event: nio.AuthenticatedToDeviceEvent,
        pin: PinnedMatrixDevice,
        target: MatrixHttpTarget,
        key: _Key,
        received: tuple[float, int],
    ) -> None:
        monotonic_received, wall_received = received
        try:
            request = HttpMatrixRequest.from_content(event.source.get("content"))
            request.check_freshness(target.boot_epoch, wall_received)
            remaining = monotonic_received + request.timeout_seconds - time.monotonic()
            if remaining <= 0:
                raise TimeoutError  # noqa: TRY301 - do not start work after the request deadline
            async with asyncio.timeout(remaining) as deadline:
                response = await self._dispatch(event, pin, target, request, deadline)
        except TimeoutError:
            response = _error(target, key, "timeout")
        except HttpProtocolError as exc:
            retry_after_ms = _RETRY_AFTER_MS if exc.code == "overloaded" else None
            response = _error(target, key, exc.code, retry_after_ms=retry_after_ms)
        except ToDeviceDroppedError:
            raise
        except Exception as exc:
            Context().run(logger.debug, "matrix_http_dispatch_failed", error_type=type(exc).__name__)
            response = _error(target, key, "internal_error")
        if response.error is not None:
            target._record_failure("request", "dispatch", response.error.code, monotonic_received)
        await self._reply(event, pin, response)

    async def _dispatch(
        self,
        event: nio.AuthenticatedToDeviceEvent,
        pin: PinnedMatrixDevice,
        target: MatrixHttpTarget,
        request: HttpMatrixRequest,
        deadline: asyncio.Timeout,
    ) -> HttpMatrixResponse:
        self._check_sender(event, pin)
        request.check_freshness(target.boot_epoch, now_ms())
        if request.body_mxc is not None and is_secret_answer_path(validate_http_path(request.path)[0]):
            raise HttpProtocolError("invalid_request")
        limit = _media_limit(cached_homeserver_max_upload_size(self.client))
        body = request.inline_body()
        reserved = 0

        def reserve(size: int) -> bool:
            nonlocal reserved
            if not target._try_reserve_bytes(size):
                return False
            reserved += size
            return True

        # The bounded download assembles ciphertext, then decodes into a separate plaintext buffer.
        if not reserve(2 * request.body_mxc.size if request.body_mxc is not None else len(body)):
            raise HttpProtocolError("overloaded")
        try:
            when = deadline.when()
            assert when is not None
            loop = asyncio.get_running_loop()
            if request.body_mxc is not None:
                body = await download_encrypted_http_body(
                    self.client,
                    request.body_mxc,
                    max_bytes=limit,
                    timeout_seconds=min(_MXC_TIMEOUT_SECONDS, when - loop.time()),
                )
                target._release_bytes(request.body_mxc.size)
                reserved -= request.body_mxc.size
            self._check_sender(event, pin)
            if target.closing:
                raise HttpProtocolError("unavailable")
            request.check_freshness(target.boot_epoch, now_ms())
            recipient_user, recipient_device = self.client.user_id, self.client.device_id
            status, headers, payload = await invoke_client_api_asgi(
                target.asgi_app,
                request=request,
                body=body,
                authenticated_user=AuthenticatedMatrixUser(
                    pin.user_id,
                    pin.device_id,
                    event.authenticated_sender.curve25519,
                    recipient=MatrixDeviceAddress(recipient_user, recipient_device)
                    if recipient_user and recipient_device
                    else None,
                ),
                timeout_seconds=when - loop.time(),
                max_response_bytes=max(MAX_INLINE_BODY_BYTES, limit),
                # The ASGI collector briefly holds two copies, as does encrypted upload.
                reserve_response_bytes=lambda size: reserve(2 * size),
            )
            self._check_sender(event, pin)
            response = HttpMatrixResponse(
                request_id=request.request_id,
                epoch=target.boot_epoch,
                status=status,
                headers=headers,
            )
            return await self._encode(response, payload, limit, when - loop.time())
        finally:
            target._release_bytes(reserved)

    async def _encode(
        self,
        response: HttpMatrixResponse,
        body: bytes,
        limit: int,
        remaining: float,
    ) -> HttpMatrixResponse:
        # NIO's Olm serializer escapes non-ASCII before encryption. Bound that actual content as well.
        if body and len(body) <= MAX_INLINE_BODY_BYTES:
            inline = replace(response, body_b64=base64.b64encode(body).decode("ascii"))
            if encoded_json_size(inline.to_content(), ensure_ascii=True) <= MAX_ENVELOPE_JSON_BYTES:
                return inline
        if body:
            media = await upload_encrypted_http_body(
                self.client,
                body,
                max_bytes=limit,
                timeout_seconds=min(_MXC_TIMEOUT_SECONDS, remaining),
            )
            response = replace(response, body_mxc=media)
        if encoded_json_size(response.to_content(), ensure_ascii=True) > MAX_ENVELOPE_JSON_BYTES:
            raise HttpProtocolError("body_too_large")
        return response

    async def _reply(
        self,
        event: nio.AuthenticatedToDeviceEvent,
        pin: PinnedMatrixDevice,
        response: HttpMatrixResponse,
    ) -> None:
        self._check_sender(event, pin)
        await send_encrypted_to_device(self.client, pin, event_type=HTTP_RESPONSE_TYPE, content=response.to_content())

    def _notice(
        self,
        event: nio.AuthenticatedToDeviceEvent,
        pin: PinnedMatrixDevice,
        target: MatrixHttpTarget,
        key: _Key,
        code: str,
    ) -> None:
        async def send() -> None:
            async with asyncio.timeout(5):
                await self._reply(event, pin, _error(target, key, code, retry_after_ms=_RETRY_AFTER_MS))

        target.send_notice(key, send, start_task=self.start_task)


def _error(target: MatrixHttpTarget, key: _Key, code: str, *, retry_after_ms: int | None = None) -> HttpMatrixResponse:
    return HttpMatrixResponse(
        request_id=key[2],
        epoch=target.boot_epoch,
        error=HttpMatrixError.for_code(code, retry_after_ms=retry_after_ms),
    )


def _media_limit(advertised: int | None) -> int:
    return MAX_MXC_BODY_BYTES if advertised is None else min(MAX_MXC_BODY_BYTES, advertised)
