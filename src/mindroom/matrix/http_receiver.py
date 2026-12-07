"""Deployment-wide admission and dispatch for authenticated Matrix HTTP requests."""
# These exceptions take closed protocol codes, not interpolated messages.
# ruff: noqa: EM101

from __future__ import annotations

import asyncio
import base64
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import nio

from mindroom.api.client_sessions import AuthenticatedMatrixUser
from mindroom.logging_config import get_logger
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.http_asgi import invoke_client_api_asgi
from mindroom.matrix.http_media import download_encrypted_http_body, upload_encrypted_http_body
from mindroom.matrix.http_protocol import (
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
)
from mindroom.matrix.joined_members import read_joined_room
from mindroom.matrix.media import cached_homeserver_max_upload_size, homeserver_max_upload_size
from mindroom.matrix.olm_to_device import (
    ToDeviceAdmission,
    ToDeviceDroppedError,
    authenticated_sender_matches,
    pinned_authenticated_sender,
    register_admitted_to_device_callback,
    send_encrypted_to_device,
)
from mindroom.matrix_openid import is_eligible_local_matrix_user

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from starlette.types import ASGIApp

    from mindroom.constants import RuntimePaths
    from mindroom.matrix.olm_to_device import ToDeviceCallbackWrapper

__all__ = ["MatrixHttpTarget", "register_matrix_http_receiver"]

logger = get_logger(__name__)
_BODY_BUDGET = 32 * 1024 * 1024
_MXC_TIMEOUT_SECONDS = MXC_IO_MAX_TIMEOUT_MS / 1000
_NOTICE_INTERVAL = 2.0
_NOTICE_CONCURRENCY = 8
_RATE_USERS = 1024
type _Key = tuple[str, str, str]


@dataclass
class MatrixHttpTarget:
    """One API target and its shared limits, owned by the orchestrator's serving event loop."""

    asgi_app: ASGIApp
    boot_epoch: str
    hello_admission: ToDeviceAdmission[str] = field(
        default_factory=lambda: ToDeviceAdmission(
            window_seconds=10.0,
            max_in_flight=16,
            max_user_in_flight=4,
            max_user_requests=16,
            max_rate_users=_RATE_USERS,
        ),
        init=False,
    )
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

    def _try_reserve_bytes(self, size: int) -> bool:
        """Reserve bytes without yielding; every caller shares the same event loop."""
        if self._bytes + size > _BODY_BUDGET:
            return False
        self._bytes += size
        return True

    def _release_bytes(self, size: int) -> None:
        """Release a handler's reservations, including on failure and cancellation."""
        self._bytes -= size

    def send_notice(self, key: _Key, send: Callable[[], Coroutine[object, object, None]]) -> None:
        """Send a bounded refusal without occupying a request slot or flooding one device."""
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
        task = asyncio.create_task(send())
        self._tasks.add(task)
        self._notices += 1

        def finished(done: asyncio.Task[None]) -> None:
            self._notices -= 1
            self._tasks.discard(done)
            if not done.cancelled() and done.exception() is not None:
                logger.debug("matrix_http_refusal_delivery_failed")

        task.add_done_callback(finished)

    async def drain(self, timeout_seconds: float = 5.0) -> None:
        """Close admission and allow started work to finish before cancelling any stragglers."""
        self.closing = True
        pending = self._tasks.copy()
        try:
            if pending:
                _, pending = await asyncio.wait(pending, timeout=timeout_seconds)
        finally:
            # If the grace wait is cancelled, the snapshot still owns all started work.
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            self.hello_admission.active.clear()
            self.request_admission.active.clear()


@dataclass(frozen=True)
class _Receiver:
    client: nio.AsyncClient
    answers_in_room: Callable[[str], bool]

    def _check_sender(self, event: nio.AuthenticatedToDeviceEvent, pin: PinnedMatrixDevice) -> None:
        if not authenticated_sender_matches(self.client, event, pin):
            raise ToDeviceDroppedError(reason="sender_device_changed")

    def _answers_hello(self, request: HttpHelloRequest) -> bool:
        return request.scope == "agent" or self.answers_in_room(request.room_id)

    def hello_for_admission(self, raw: object) -> HttpHelloRequest | None:
        try:
            request = HttpHelloRequest.from_content(raw)
        except HttpProtocolError:
            return None
        # All bots receive the same discovery ID. Only the elected bot may reserve it.
        return request if self._answers_hello(request) else None

    async def hello(
        self,
        event: nio.AuthenticatedToDeviceEvent,
        pin: PinnedMatrixDevice,
        target: MatrixHttpTarget,
        request: HttpHelloRequest,
    ) -> None:
        if not self._answers_hello(request):
            return
        room = await read_joined_room(self.client, request.room_id)
        self._check_sender(event, pin)
        if room is None or not {pin.user_id, self.client.user_id}.issubset(room.users):
            return
        limit = cached_homeserver_max_upload_size(self.client)
        if limit is None:
            # Discover an advertised cap on first contact without making hello depend on the media endpoint.
            try:
                async with asyncio.timeout(1):
                    limit = await homeserver_max_upload_size(self.client)
            except TimeoutError:
                pass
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

    async def request(
        self,
        event: nio.AuthenticatedToDeviceEvent,
        pin: PinnedMatrixDevice,
        target: MatrixHttpTarget,
        key: _Key,
        received: tuple[float, int],
    ) -> None:
        try:
            request = HttpMatrixRequest.from_content(event.source.get("content"))
            monotonic_received, wall_received = received
            request.check_freshness(target.boot_epoch, wall_received)
            remaining = monotonic_received + request.timeout_seconds - time.monotonic()
            if remaining <= 0:
                raise TimeoutError  # noqa: TRY301 - do not start work after the request deadline
            async with asyncio.timeout(remaining) as deadline:
                response = await self._dispatch(event, pin, target, request, deadline)
        except TimeoutError:
            response = _error(target, key, "timeout")
        except HttpProtocolError as exc:
            if exc.code == "overloaded":
                self.notice(event, pin, target, key, exc.code)
                return
            response = _error(target, key, exc.code)
        except ToDeviceDroppedError:
            raise
        except Exception as exc:
            logger.warning("matrix_http_dispatch_failed", error_type=type(exc).__name__)
            response = _error(target, key, "internal_error")
        await self.reply(event, pin, response)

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
        limit = _media_limit(cached_homeserver_max_upload_size(self.client))
        body = request.inline_body()
        reserved = 0

        def reserve(size: int) -> bool:
            nonlocal reserved
            if not target._try_reserve_bytes(size):
                return False
            reserved += size
            return True

        if not reserve(request.body_mxc.size if request.body_mxc is not None else len(body)):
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
            self._check_sender(event, pin)
            if target.closing:
                raise HttpProtocolError("unavailable")
            request.check_freshness(target.boot_epoch, now_ms())
            status, headers, payload = await invoke_client_api_asgi(
                target.asgi_app,
                request=request,
                body=body,
                authenticated_user=AuthenticatedMatrixUser(
                    pin.user_id,
                    pin.device_id,
                    event.authenticated_sender.curve25519,
                ),
                timeout_seconds=when - loop.time(),
                max_response_bytes=max(MAX_INLINE_BODY_BYTES, limit),
                reserve_response_bytes=reserve,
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

    async def reply(
        self,
        event: nio.AuthenticatedToDeviceEvent,
        pin: PinnedMatrixDevice,
        response: HttpMatrixResponse,
    ) -> None:
        self._check_sender(event, pin)
        await send_encrypted_to_device(self.client, pin, event_type=HTTP_RESPONSE_TYPE, content=response.to_content())

    def notice(
        self,
        event: nio.AuthenticatedToDeviceEvent,
        pin: PinnedMatrixDevice,
        target: MatrixHttpTarget,
        key: _Key,
        code: str,
    ) -> None:
        async def send() -> None:
            async with asyncio.timeout(5):
                await self.reply(event, pin, _error(target, key, code, retry_after_ms=2000))

        target.send_notice(key, send)


def _error(target: MatrixHttpTarget, key: _Key, code: str, *, retry_after_ms: int | None = None) -> HttpMatrixResponse:
    return HttpMatrixResponse(
        request_id=key[2],
        epoch=target.boot_epoch,
        error=HttpMatrixError.for_code(code, retry_after_ms=retry_after_ms),
    )


def _media_limit(advertised: int | None) -> int:
    return MAX_MXC_BODY_BYTES if advertised is None else min(MAX_MXC_BODY_BYTES, advertised)


def register_matrix_http_receiver(  # noqa: C901 - admission and its queued callback share their closure
    *,
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
    answers_in_room: Callable[[str], bool],
    target_getter: Callable[[], MatrixHttpTarget | None],
    callback_wrapper: ToDeviceCallbackWrapper,
) -> None:
    """Admit authenticated local callers before the bot's wrapper schedules work."""
    receiver = _Receiver(client, answers_in_room)
    queued: dict[int, tuple[MatrixHttpTarget, HttpHelloRequest | None, _Key, asyncio.TimerHandle, int]] = {}

    def admit(event: nio.AuthenticatedToDeviceEvent) -> bool:
        if (
            not isinstance(event, nio.AuthenticatedToDeviceEvent)
            or event.type not in {HTTP_REQUEST_TYPE, HTTP_HELLO_REQUEST_TYPE}
            or not is_eligible_local_matrix_user(event.sender, runtime_paths)
        ):
            return False
        if (target := target_getter()) is None or target.closing:
            return False
        pin = pinned_authenticated_sender(client, event, PinnedMatrixDevice)
        raw = event.source.get("content")
        request_id = request_id_from_content(raw)
        if pin is None or request_id is None:
            return False
        hello = None
        if event.type == HTTP_HELLO_REQUEST_TYPE and (hello := receiver.hello_for_admission(raw)) is None:
            return False
        admission = target.hello_admission if hello is not None else target.request_admission
        key = (pin.user_id, pin.device_id, request_id)
        if (reason := admission.reserve(key, pin)) is not None:
            if hello is None and reason != "duplicate_in_flight":
                code = (
                    "overloaded" if reason in {"rate_limited_global", "rate_limited_user_inflight"} else "rate_limited"
                )
                receiver.notice(event, pin, target, key, code)
            return False

        def forget() -> None:
            # The owner can cancel a queued callback before it enters on_event.
            if queued.pop(id(event), None) is not None:
                admission.active.pop(key, None)

        expiry = asyncio.get_running_loop().call_later(admission.window_seconds, forget)
        queued[id(event)] = (target, hello, key, expiry, now_ms())
        return True

    async def on_event(event: nio.AuthenticatedToDeviceEvent) -> None:
        entry = queued.pop(id(event), None)
        if entry is None:
            return
        target, hello, key, expiry, wall_received = entry
        admission = target.hello_admission if hello is not None else target.request_admission
        expiry.cancel()
        if target.closing:
            admission.active.pop(key, None)
            return
        task = asyncio.current_task()
        assert task is not None
        target._tasks.add(task)

        async def respond(pin: PinnedMatrixDevice) -> None:
            receiver._check_sender(event, pin)
            if hello is not None:
                await receiver.hello(event, pin, target, hello)
            else:
                received = admission.active[key][0] - admission.window_seconds
                await receiver.request(event, pin, target, key, (received, wall_received))

        try:
            await admission.run_admitted(
                key,
                respond,
                on_drop=lambda _reason, _received: None,
                on_error=lambda exc, _: logger.debug("matrix_http_delivery_failed", error_type=type(exc).__name__),
            )
        finally:
            target._tasks.discard(task)

    register_admitted_to_device_callback(client, admit=admit, on_event=on_event, callback_wrapper=callback_wrapper)
