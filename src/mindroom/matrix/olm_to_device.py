"""Pinned Olm transport and current application authorization for to-device events."""

from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING

import nio
from aiohttp import ClientError

from mindroom.matrix.client_session import MatrixToDeviceSendAbortedError, MindRoomAsyncClient

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Hashable, Mapping
    from contextlib import AbstractContextManager
    from typing import Literal

    from nio.crypto import OlmDevice

    from mindroom.matrix.device_identity import PinnedMatrixDevice


type _ToDeviceCallback = Callable[[nio.AuthenticatedToDeviceEvent], Awaitable[None]]
type ToDeviceCallbackWrapper = Callable[[_ToDeviceCallback], Callable[..., Awaitable[None]]]


class OlmToDeviceError(RuntimeError):
    """One pinned encrypted to-device operation failed closed."""


class OlmToDeviceSendAbortedError(OlmToDeviceError):
    """Recompute the reply under the current application policy before retrying."""


class ToDeviceDroppedError(Exception):
    """A request this device declines without replying."""

    def __init__(self, *, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


async def resolve_pinned_device(client: nio.AsyncClient, target: PinnedMatrixDevice) -> OlmDevice:
    """Refresh and validate one pinned identity without changing global device trust."""
    olm = client.olm
    if olm is None:
        msg = "Matrix Olm support is unavailable."
        raise OlmToDeviceError(msg)
    try:
        response = await client.keys_query(user_set={target.user_id})
    except (nio.LocalProtocolError, ClientError, TimeoutError) as exc:
        msg = f"Matrix device-key query failed for {target.user_id}: {exc}"
        raise OlmToDeviceError(msg) from exc
    if not isinstance(response, nio.KeysQueryResponse) or target.user_id.partition(":")[2] in response.failures:
        msg = f"Matrix device-key query failed for {target.user_id}: {response}"
        raise OlmToDeviceError(msg)
    payload = response.device_keys.get(target.user_id, {}).get(target.device_id)
    device = olm.device_store[target.user_id].get(target.device_id)
    if not isinstance(payload, dict) or device is None or device.deleted or device.blacklisted:
        msg = f"Pinned Matrix device {target.user_id} {target.device_id} is unavailable or blocked."
        raise OlmToDeviceError(msg)
    keys = payload.get("keys")
    if (
        not isinstance(keys, dict)
        or payload.get("user_id") != target.user_id
        or payload.get("device_id") != target.device_id
        or keys.get(f"ed25519:{target.device_id}") != target.ed25519
        or device.ed25519 != target.ed25519
        or keys.get(f"curve25519:{target.device_id}") != device.curve25519
        or not olm.verify_json(payload, target.ed25519, target.user_id, target.device_id)
    ):
        msg = f"Pinned Matrix device fingerprint mismatch for {target.user_id} {target.device_id}."
        raise OlmToDeviceError(msg)
    return device


async def send_encrypted_to_device(
    client: nio.AsyncClient,
    target: PinnedMatrixDevice,
    *,
    event_type: str,
    content: Mapping[str, object],
    authorize: Callable[[], bool] | None = None,
    delivery_key: str | None = None,
    volatile: bool = False,
) -> None:
    """Let NIO own pinned encryption and retries, optionally gated by live policy."""
    if volatile and (authorize is not None or delivery_key is not None):
        msg = "volatile=True cannot be combined with authorize or delivery_key."
        raise OlmToDeviceError(msg)
    message = nio.ToDeviceMessage(event_type, target.user_id, target.device_id, dict(content))
    scope: AbstractContextManager[str | None] = nullcontext(None)
    if authorize is not None:
        if not isinstance(client, MindRoomAsyncClient):
            msg = "Scoped encrypted delivery requires MindRoomAsyncClient."
            raise OlmToDeviceError(msg)
        digest = None
        if delivery_key is not None:
            canonical = json.dumps(
                [delivery_key, target.user_id, target.device_id, target.ed25519, event_type, message.content],
                sort_keys=True,
                separators=(",", ":"),
            )
            digest = sha256(canonical.encode()).hexdigest()[:32]
        scope = client.scoped_to_device_send(authorize, delivery_digest=digest)
    try:
        if volatile:
            response = await client.encrypted_to_device(message, recipient_ed25519=target.ed25519, volatile=True)
        else:
            with scope as tx_id:
                transaction = {} if tx_id is None else {"tx_id": tx_id}
                response = await client.encrypted_to_device(message, recipient_ed25519=target.ed25519, **transaction)
    except MatrixToDeviceSendAbortedError as exc:
        msg = "Live authorization changed before encrypted Matrix delivery."
        raise OlmToDeviceSendAbortedError(msg) from exc
    except (nio.LocalProtocolError, nio.EncryptionError, ClientError, TimeoutError) as exc:
        msg = f"Encrypted Matrix delivery failed for {target.user_id} {target.device_id}: {exc}"
        raise OlmToDeviceError(msg) from exc
    if isinstance(response, nio.ToDeviceError):
        msg = f"Encrypted Matrix delivery failed for {target.user_id} {target.device_id}: {response}"
        raise OlmToDeviceError(msg)


def authenticated_sender_is_current(client: nio.AsyncClient, event: nio.ToDeviceEvent) -> bool:
    """Require captured Olm identity to remain active and unblocked in the current store."""
    if not isinstance(event, nio.AuthenticatedToDeviceEvent) or client.olm is None:
        return False
    identity = event.authenticated_sender
    if event.sender != identity.user_id:
        return False
    device = client.olm.device_store[identity.user_id].get(identity.device_id)
    return (
        device is not None
        and not device.deleted
        and not device.blacklisted
        and device.ed25519 == identity.ed25519
        and device.curve25519 == identity.curve25519
    )


def pinned_authenticated_sender(
    client: nio.AsyncClient,
    event: nio.AuthenticatedToDeviceEvent,
    pin_type: type[PinnedMatrixDevice],
) -> PinnedMatrixDevice | None:
    """Pin the authenticated sender if still current, using the receiver's device identity type."""
    if not authenticated_sender_is_current(client, event):
        return None
    identity = event.authenticated_sender
    return pin_type(identity.user_id, identity.device_id, identity.ed25519)


def authenticated_sender_matches(
    client: nio.AsyncClient,
    event: nio.AuthenticatedToDeviceEvent,
    expected: PinnedMatrixDevice,
) -> bool:
    """Require both current authority and the exact pinned historical sender identity."""
    if not authenticated_sender_is_current(client, event):
        return False
    identity = event.authenticated_sender
    return (
        identity.user_id == expected.user_id
        and identity.device_id == expected.device_id
        and identity.ed25519 == expected.ed25519
    )


type _WorkPhase = Literal["scope", "preparation", "revalidation", "encrypted_send"]


@dataclass(slots=True)
class ToDevicePhaseTiming:
    """Track time spent in receiver phases, without attributing the cause of a stall."""

    _phase: Literal["queue"] | _WorkPhase = field(default="queue", init=False)
    _work_started: float | None = field(default=None, init=False)
    _phase_started: float | None = field(default=None, init=False)
    _completed_ms: dict[str, int] = field(default_factory=dict, init=False)

    def enter(self, phase: _WorkPhase) -> None:
        """Mark a receiver phase, up to the handoff to the encrypted transport."""
        now = time.monotonic()
        if self._phase_started is not None:
            self._completed_ms[f"{self._phase}_ms"] = round((now - self._phase_started) * 1000)
        if self._work_started is None:
            self._work_started = now
        self._phase = phase
        self._phase_started = now

    def timeout_fields(self, received: float) -> dict[str, object]:
        """Time spent queued, in the interrupted phase, and in the receiver overall."""
        now = time.monotonic()
        work_started = now if self._work_started is None else self._work_started
        phase_started = received if self._phase_started is None else self._phase_started
        return {
            "phase": self._phase,
            "queue_ms": round((work_started - received) * 1000),
            "phase_ms": round((now - phase_started) * 1000),
            "elapsed_ms": round((now - received) * 1000),
        }

    def answered_fields(self, received: float) -> dict[str, object]:
        """Return queue, receiver, and individual phase durations for an answered request."""
        fields = self.timeout_fields(received)
        phase, phase_ms = fields.pop("phase"), fields.pop("phase_ms")
        return {**self._completed_ms, **fields, f"{phase}_ms": phase_ms}


@dataclass(kw_only=True)
class ToDeviceAdmission[Request: Hashable]:
    """Bound queued work and per-user request rates for one receiver."""

    window_seconds: float
    max_in_flight: int
    max_user_in_flight: int
    max_user_requests: int
    max_rate_users: int
    suppress_expired_duplicates: bool = False
    active: dict[tuple[str, str, Request], tuple[float, PinnedMatrixDevice]] = field(default_factory=dict, init=False)
    rates: OrderedDict[str, list[float]] = field(default_factory=OrderedDict, init=False)
    _expired: OrderedDict[tuple[Request, PinnedMatrixDevice], float] = field(default_factory=OrderedDict, init=False)

    def reserve(self, key: tuple[str, str, Request], target: PinnedMatrixDevice) -> str | None:
        """Reserve the request until its callback releases it, or return a refusal reason key."""
        user_id = key[0]
        now = time.monotonic()
        if (reason := self._duplicate_reason(key, target, now)) is not None:
            return reason
        if len(self.active) >= self.max_in_flight:
            return "rate_limited_global"
        # One user may log in many devices, but they all share the same budget.
        if sum(sender == user_id for sender, _, _ in self.active) >= self.max_user_in_flight:
            return "rate_limited_user_inflight"
        cutoff = now - self.window_seconds
        while self.rates and next(iter(self.rates.values()))[-1] <= cutoff:
            self.rates.popitem(last=False)
        if user_id not in self.rates and len(self.rates) >= self.max_rate_users:
            return "rate_limited_global_users"
        recent = [stamp for stamp in self.rates.get(user_id, []) if stamp > cutoff]
        if len(recent) >= self.max_user_requests:
            return "rate_limited_user_window"
        self.rates[user_id] = [*recent, now]
        self.rates.move_to_end(user_id)
        self.active[key] = (now + self.window_seconds, target)
        return None

    def user_window_wait_seconds(self, user_id: str) -> float:
        """After a window refusal, return the time until a slot opens for the user."""
        oldest_live = self.rates[user_id][-self.max_user_requests]
        return max(0.0, oldest_live - (time.monotonic() - self.window_seconds))

    def _duplicate_reason(self, key: tuple[str, str, Request], target: PinnedMatrixDevice, now: float) -> str | None:
        if key in self.active:
            return "duplicate_in_flight"
        while self._expired and next(iter(self._expired.values())) <= now:
            self._expired.popitem(last=False)
        return "duplicate_expired" if self._expired and (key[2], target) in self._expired else None

    def suppress_duplicates(self, request: Request, target: PinnedMatrixDevice, *, limit: int) -> None:
        """Ignore copies from this device for one window, evicting the oldest entry at capacity."""
        self._expired[request, target] = time.monotonic() + self.window_seconds
        if len(self._expired) > limit:
            self._expired.popitem(last=False)

    def _report_timeout(
        self,
        request: Request,
        target: PinnedMatrixDevice,
        received: float,
        on_timeout: Callable[[float], object] | None,
        on_drop: Callable[[str, float], object],
    ) -> None:
        if self.suppress_expired_duplicates:
            # Keep at most one wave of expired reservations, without extending it on retries.
            self.suppress_duplicates(request, target, limit=self.max_in_flight)
        if on_timeout is None:
            on_drop("timeout", received)
        else:
            on_timeout(received)

    async def run_admitted[Result](
        self,
        key: tuple[str, str, Request],
        handler: Callable[[PinnedMatrixDevice], Awaitable[Result]],
        *,
        on_drop: Callable[[str, float], object],
        on_error: Callable[[Exception, float], None],
        on_answered: Callable[[Result, float], None] | None = None,
        on_timeout: Callable[[float], object] | None = None,
    ) -> None:
        """Run reserved work under its original deadline and report the outcome and receipt time."""
        if (admitted := self.active.get(key)) is None:
            return
        deadline, target = admitted
        received = deadline - self.window_seconds
        remaining = deadline - time.monotonic()
        deadline_scope = asyncio.timeout(remaining)
        try:
            # A zero-delay timeout alone lets the handler run until it yields.
            if remaining <= 0:
                self._report_timeout(key[2], target, received, on_timeout, on_drop)
                return
            async with deadline_scope:
                result = await handler(target)
        except ToDeviceDroppedError as dropped:
            on_drop(dropped.reason, received)
        except asyncio.CancelledError:
            on_drop("cancelled", received)
            raise
        except Exception as exc:
            # An inner TimeoutError is not the expiry of this request deadline.
            if isinstance(exc, TimeoutError) and deadline_scope.expired():
                self._report_timeout(key[2], target, received, on_timeout, on_drop)
                return
            on_error(exc, received)
        else:
            if on_answered is not None:
                on_answered(result, received)
        finally:
            self.active.pop(key, None)


def register_admitted_to_device_callback(
    client: nio.AsyncClient,
    *,
    admit: Callable[[nio.AuthenticatedToDeviceEvent], bool],
    on_event: _ToDeviceCallback,
    callback_wrapper: ToDeviceCallbackWrapper,
) -> None:
    """Admit synchronously before the task wrapper schedules any work."""
    wrapped = callback_wrapper(on_event)

    async def callback(event: nio.AuthenticatedToDeviceEvent) -> None:
        if admit(event):
            await wrapped(event)

    client.add_to_device_callback(callback, nio.AuthenticatedToDeviceEvent)


__all__ = [
    "OlmToDeviceError",
    "OlmToDeviceSendAbortedError",
    "ToDeviceAdmission",
    "ToDeviceCallbackWrapper",
    "ToDeviceDroppedError",
    "ToDevicePhaseTiming",
    "authenticated_sender_is_current",
    "authenticated_sender_matches",
    "pinned_authenticated_sender",
    "register_admitted_to_device_callback",
    "resolve_pinned_device",
    "send_encrypted_to_device",
]
