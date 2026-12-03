"""Cloud-side request/response client for one Matrix desktop device."""

from __future__ import annotations

import asyncio
import threading
import time
import weakref
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from nio import AuthenticatedToDeviceEvent

from mindroom.desktop.browser_contract import PARALLEL_EXPLICIT_TARGETS, parallel_browser_target
from mindroom.desktop.protocol import (
    DESKTOP_BROWSER_ACTIONS,
    DESKTOP_COMMAND_EVENT_TYPE,
    DESKTOP_CONTROL_ACTIONS,
    DESKTOP_RESPONSE_EVENT_TYPE,
    DesktopCommand,
    DesktopProtocolError,
    DesktopResponse,
    event_content,
)
from mindroom.matrix.olm_to_device import (
    OlmToDeviceError,
    PinnedMatrixDevice,
    authenticated_sender_matches,
    send_encrypted_to_device,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import nio


class DesktopRequestError(RuntimeError):
    """One remote desktop request failed before producing a valid result."""

    def __init__(self, message: str, *, request_id: str | None = None) -> None:
        super().__init__(message)
        self.request_id = request_id
        self.action_outcome = "unknown" if request_id is not None else "not_sent"


_HANDLE_ACTIONS = frozenset({"check_shell", "kill_shell"})
_SHELL_CONCURRENT_ACTIONS = frozenset({"status", "request_status", "check_shell", "kill_shell"})
_READ_ONLY_ACTIONS = frozenset(
    {
        "status",
        "request_status",
        "list_apps",
        "get_app_state",
        "wait_for",
        "screenshot",
        "browser_observe",
        "list_folders",
        "list_directory",
        "read_file",
    },
)


def _command_handle(command: DesktopCommand) -> str | None:
    if command.action not in _HANDLE_ACTIONS:
        return None
    raw_handle = command.parameters.get("handle")
    if isinstance(raw_handle, str) and raw_handle:
        return f"handle:{raw_handle}"
    if command.action == "kill_shell":
        raw_request_id = command.parameters.get("request_id")
        if isinstance(raw_request_id, str) and raw_request_id:
            return f"request_id:{raw_request_id}"
    return None


def _actions_conflict(
    in_flight_action: str,
    in_flight_handle: str | None,
    new_action: str,
    new_handle: str | None,
) -> bool:
    if in_flight_action in _HANDLE_ACTIONS or new_action in _HANDLE_ACTIONS:
        if in_flight_action in _HANDLE_ACTIONS and new_action in _HANDLE_ACTIONS:
            return in_flight_handle is None or new_handle is None or in_flight_handle == new_handle
        return False
    if in_flight_action == "run_shell":
        return new_action not in _SHELL_CONCURRENT_ACTIONS
    if new_action == "run_shell":
        return in_flight_action not in _SHELL_CONCURRENT_ACTIONS
    return not (in_flight_action in _READ_ONLY_ACTIONS and new_action in _READ_ONLY_ACTIONS)


_BROWSER_STABLE_NEGATIVE_TTL_SECONDS = 30.0
_DEFAULT_CAPABILITY_TTL_SECONDS = 300.0
_MAX_CACHED_CAPABILITY_DEVICES = 256


@dataclass(frozen=True, slots=True)
class DeviceCapabilities:
    """Observed or inferred optimization capabilities for one paired desktop helper."""

    observation_modes: frozenset[str] | None = None
    max_settle_ms: int | None = None
    unsupported_parameters: frozenset[str] = frozenset()
    version: str | None = None
    recorded_at: float | None = None
    parallel_explicit_targets: bool = False
    parallel_recorded_at: float | None = None


class DeviceCapabilitiesCache:
    """Bounded per-device capability cache refreshed on status replies and skew rejections."""

    def __init__(
        self,
        *,
        ttl_seconds: float = _DEFAULT_CAPABILITY_TTL_SECONDS,
        max_entries: int = _MAX_CACHED_CAPABILITY_DEVICES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock
        self._entries: OrderedDict[PinnedMatrixDevice, DeviceCapabilities] = OrderedDict()

    def get(self, target: PinnedMatrixDevice) -> DeviceCapabilities | None:
        """Return non-expired capabilities for ``target``, or ``None`` when uncached/expired."""
        entry = self._entries.get(target)
        if entry is None:
            return None
        now = self._clock()
        if self._expired(entry.recorded_at, now):
            entry = DeviceCapabilities(
                parallel_explicit_targets=entry.parallel_explicit_targets,
                parallel_recorded_at=entry.parallel_recorded_at,
            )
        if self._expired(entry.parallel_recorded_at, now):
            entry = replace(entry, parallel_explicit_targets=False, parallel_recorded_at=None)
        if entry.recorded_at is None and entry.parallel_recorded_at is None:
            self._entries.pop(target, None)
            return None
        self._entries[target] = entry
        self._entries.move_to_end(target)
        return entry

    def _expired(self, stamp: float | None, now: float) -> bool:
        return stamp is None or now - stamp > self._ttl_seconds

    def set(self, target: PinnedMatrixDevice, capabilities: DeviceCapabilities) -> DeviceCapabilities:
        """Store native capabilities with a fresh native timestamp."""
        return self._store(target, replace(capabilities, recorded_at=self._clock()))

    def record_browser_parallel(self, target: PinnedMatrixDevice, parallel: bool) -> None:
        """Record a browser observation without making any native observation fresher."""
        existing = self.get(target) or DeviceCapabilities()
        self._store(target, replace(existing, parallel_explicit_targets=parallel, parallel_recorded_at=self._clock()))

    def _store(self, target: PinnedMatrixDevice, entry: DeviceCapabilities) -> DeviceCapabilities:
        now = self._clock()
        if target not in self._entries:
            for key in [
                k
                for k, v in self._entries.items()
                if self._expired(v.recorded_at, now) and self._expired(v.parallel_recorded_at, now)
            ]:
                self._entries.pop(key, None)
            while len(self._entries) >= self._max_entries:
                self._entries.popitem(last=False)
        self._entries[target] = entry
        self._entries.move_to_end(target)
        return entry

    def update_from_status(
        self,
        target: PinnedMatrixDevice,
        status_result: Mapping[str, object],
    ) -> DeviceCapabilities | None:
        """Parse and cache helper capabilities from a successful ``status`` reply."""
        bridge = status_result.get("bridge")
        if not isinstance(bridge, dict):
            existing = self.get(target)
            if existing is not None and existing.parallel_explicit_targets:
                self.record_browser_parallel(target, False)
            return None
        raw_modes = bridge.get("observation_modes")
        raw_settle = bridge.get("max_settle_ms")
        raw_version = bridge.get("version")
        browser = bridge.get("browser")
        parallel = isinstance(browser, dict) and browser.get(PARALLEL_EXPLICIT_TARGETS) is True
        return self.set(
            target,
            DeviceCapabilities(
                observation_modes=(
                    frozenset(m for m in raw_modes if isinstance(m, str))
                    if isinstance(raw_modes, list)
                    else frozenset({"both"})
                ),
                max_settle_ms=(
                    raw_settle
                    if isinstance(raw_settle, int) and not isinstance(raw_settle, bool) and raw_settle >= 0
                    else 0
                ),
                version=raw_version if isinstance(raw_version, str) and raw_version else None,
                parallel_explicit_targets=parallel,
                parallel_recorded_at=self._clock() if parallel else None,
            ),
        )

    def record_unsupported(
        self,
        target: PinnedMatrixDevice,
        *,
        observation_modes: frozenset[str] | None = None,
        max_settle_ms: int | None = None,
        unsupported_parameters: frozenset[str] | None = None,
    ) -> DeviceCapabilities:
        """Merge newly discovered optimization limits into ``target``'s cached capabilities."""
        existing = self.get(target)
        prev_modes = existing.observation_modes if existing is not None else None
        prev_settle = existing.max_settle_ms if existing is not None else None
        prev_unsupported = existing.unsupported_parameters if existing is not None else frozenset()
        return self.set(
            target,
            DeviceCapabilities(
                observation_modes=(
                    prev_modes
                    if observation_modes is None
                    else (observation_modes if prev_modes is None else prev_modes & observation_modes)
                ),
                max_settle_ms=(
                    prev_settle
                    if max_settle_ms is None
                    else (max_settle_ms if prev_settle is None else min(prev_settle, max_settle_ms))
                ),
                unsupported_parameters=(
                    prev_unsupported if unsupported_parameters is None else prev_unsupported | unsupported_parameters
                ),
                version=existing.version if existing is not None else None,
                parallel_explicit_targets=existing is not None and existing.parallel_explicit_targets,
                parallel_recorded_at=existing.parallel_recorded_at if existing is not None else None,
            ),
        )


@dataclass(frozen=True, slots=True)
class _PendingDesktopResponse:
    target: PinnedMatrixDevice
    session_id: str
    action: str
    future: asyncio.Future[DesktopResponse]
    handle: str | None = None
    browser_target: str | None = None

    def conflicts(self, action: str, handle: str | None, browser_target: str | None, *, parallel: bool) -> bool:
        actions = {self.action, action}
        if parallel and actions & DESKTOP_BROWSER_ACTIONS:
            if "request_status" in actions:
                return False
            if not actions & _HANDLE_ACTIONS:
                return not (
                    self.browser_target is not None
                    and browser_target is not None
                    and (self.browser_target != browser_target or actions == {"browser_observe"})
                )
        return _actions_conflict(self.action, self.handle, action, handle)


type _BrowserCaller = tuple[PinnedMatrixDevice, tuple[str, str]]


class DesktopResponseRouter:
    """Correlate authenticated desktop responses arriving on one live Matrix client."""

    def __init__(self, client: nio.AsyncClient) -> None:
        self._client_ref = weakref.ref(client)
        self._pending: dict[str, _PendingDesktopResponse] = {}
        self._send_locks: dict[PinnedMatrixDevice, asyncio.Lock] = {}
        self.capabilities = DeviceCapabilitiesCache()
        self._browser_stable: OrderedDict[_BrowserCaller, tuple[bool, float]] = OrderedDict()
        self._browser_probes: weakref.WeakValueDictionary[_BrowserCaller, asyncio.Lock] = weakref.WeakValueDictionary()
        client.add_to_device_callback(self.on_to_device_event, AuthenticatedToDeviceEvent)

    def browser_probe_lock(self, target: PinnedMatrixDevice, scope: tuple[str, str]) -> asyncio.Lock:
        """Coalesce stable-target preflights only within the same authorized caller's scope."""
        return self._browser_probes.setdefault((target, scope), asyncio.Lock())

    def browser_stable_targeting(self, target: PinnedMatrixDevice, scope: tuple[str, str]) -> bool | None:
        """Return a caller's own recent stable-targeting observation."""
        key = (target, scope)
        if (entry := self._browser_stable.get(key)) is None:
            return None
        stable, observed_at = entry
        ttl = _DEFAULT_CAPABILITY_TTL_SECONDS if stable else _BROWSER_STABLE_NEGATIVE_TTL_SECONDS
        if time.monotonic() - observed_at >= ttl:
            self._browser_stable.pop(key)
            return None
        self._browser_stable.move_to_end(key)
        return stable

    def _learn_browser_reply(
        self,
        target: PinnedMatrixDevice,
        command: DesktopCommand,
        response: DesktopResponse,
    ) -> None:
        key = (target, (command.requester_id, command.agent_name))
        if not response.ok:
            if "stable page identity is unavailable" in (response.error or ""):
                self._browser_stable.pop(key, None)
            return
        action = command.parameters.get("browser_action")
        if (
            action != "stop"
            and response.result.get("action_outcome") == "unknown"
            and (PARALLEL_EXPLICIT_TARGETS not in response.result)
        ):
            return  # A journal receipt is not a capability observation.
        previous = self.capabilities.get(target) or DeviceCapabilities()
        parallel = action != "stop" and response.result.get(PARALLEL_EXPLICIT_TARGETS) is True
        self.capabilities.record_browser_parallel(target, parallel)
        if action == "stop" or (previous.parallel_explicit_targets and not parallel):
            self._forget_browser_stability(target)
        if action == "stop":
            return
        stable = response.result.get("stable_targeting")
        if not isinstance(stable, bool):
            if action != "status":
                return
            stable = False  # An authorized legacy status without stable targeting.
        self._browser_stable[key] = (stable, time.monotonic())
        self._browser_stable.move_to_end(key)
        if len(self._browser_stable) > _MAX_CACHED_CAPABILITY_DEVICES:
            self._browser_stable.popitem(last=False)

    def _learn_desktop_status(self, target: PinnedMatrixDevice, response: DesktopResponse) -> None:
        previous = self.capabilities.get(target)
        current = self.capabilities.update_from_status(target, response.result)
        if (
            previous is not None
            and previous.parallel_explicit_targets
            and (current is None or not current.parallel_explicit_targets)
        ):
            self._forget_browser_stability(target)

    def _forget_browser_stability(self, target: PinnedMatrixDevice) -> None:
        for key in [key for key in self._browser_stable if key[0] == target]:
            del self._browser_stable[key]

    async def request(
        self,
        target: PinnedMatrixDevice,
        command: DesktopCommand,
        *,
        timeout_seconds: float,
    ) -> DesktopResponse:
        """Send one command and wait for its exact pinned response."""
        try:
            command = DesktopCommand.from_content(command.to_content())
        except DesktopProtocolError as exc:
            msg = f"Desktop command is invalid and was not sent: {exc}"
            raise DesktopRequestError(msg) from exc
        if command.request_id in self._pending:
            msg = f"Desktop request ID is already pending: {command.request_id}."
            raise DesktopRequestError(msg)
        handle = _command_handle(command)
        browser_target = parallel_browser_target(command)
        caps = self.capabilities.get(target)
        parallel = caps is not None and caps.parallel_explicit_targets
        if any(
            entry.target == target and entry.conflicts(command.action, handle, browser_target, parallel=parallel)
            for entry in self._pending.values()
        ):
            msg = "A desktop request is already in progress for this device; inspect its result before the next action."
            raise DesktopRequestError(msg)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[DesktopResponse] = loop.create_future()
        self._pending[command.request_id] = _PendingDesktopResponse(
            target=target,
            session_id=command.session_id,
            action=command.action,
            future=future,
            handle=handle,
            browser_target=browser_target,
        )
        send_lock = self._send_locks.setdefault(target, asyncio.Lock())
        try:
            try:
                async with asyncio.timeout(timeout_seconds):
                    async with send_lock:
                        client = self._client_ref()
                        if client is None:
                            msg = "Desktop Matrix client closed before the request could be sent."
                            raise DesktopRequestError(msg)
                        await send_encrypted_to_device(
                            client,
                            target,
                            event_type=DESKTOP_COMMAND_EVENT_TYPE,
                            content=command.to_content(),
                        )
                    response = await future
                    if command.action == "status" and response.ok:
                        self._learn_desktop_status(target, response)
                    elif command.action in DESKTOP_BROWSER_ACTIONS:
                        self._learn_browser_reply(target, command, response)
                    return response
            except TimeoutError as exc:
                msg = _timeout_message(command, timeout_seconds=timeout_seconds)
                raise DesktopRequestError(msg, request_id=command.request_id) from exc
            except OlmToDeviceError as exc:
                msg = (
                    f"Desktop delivery failed: {exc}. The action outcome is unknown; do not repeat automatically. "
                    f"Query request_status with request_id={command.request_id!r}."
                )
                raise DesktopRequestError(msg, request_id=command.request_id) from exc
        finally:
            self._pending.pop(command.request_id, None)
            if not any(entry.target == target for entry in self._pending.values()):
                self._send_locks.pop(target, None)

    def on_to_device_event(self, event: nio.ToDeviceEvent) -> None:
        """Resolve a waiter only for a valid response from its exact pinned device."""
        if not isinstance(event, AuthenticatedToDeviceEvent):
            return
        if event.type != DESKTOP_RESPONSE_EVENT_TYPE:
            return
        try:
            response = DesktopResponse.from_content(event_content(event.source))
        except DesktopProtocolError:
            return
        pending = self._pending.get(response.request_id)
        if pending is None or pending.future.done():
            return
        if response.session_id != pending.session_id:
            return
        client = self._client_ref()
        if client is None or not authenticated_sender_matches(client, event, pending.target):
            return
        pending.future.set_result(response)


def _timeout_message(command: DesktopCommand, *, timeout_seconds: float) -> str:
    message = (
        f"Desktop device did not answer within {timeout_seconds:g} seconds. "
        "Ensure the local `mindroom desktop run` process is running; do not guess another command name or flags."
        f" Query request_status with request_id={command.request_id!r} to recover the recorded outcome."
    )
    if command.action == "run_shell":
        return (
            f"{message} The command may still be awaiting local approval, may have run, or may still be running; "
            "do not run the command again automatically."
        )
    if command.action == "check_shell":
        return (
            f"{message} A finished handle's output is handed over only once, so do not call check_shell again "
            "for this handle; call it again only if request_status reports not_found."
        )
    if command.action == "kill_shell":
        return f"{message} The kill outcome is unknown; query request_status before deciding the next step."
    if command.action not in DESKTOP_CONTROL_ACTIONS:
        return message
    recovery_action = (
        "browser_read(action='tabs' or 'snapshot', target='desktop')"
        if command.action in DESKTOP_BROWSER_ACTIONS
        else "get_app_state"
    )
    return (
        f"{message} The action outcome is unknown and it may have completed; do not repeat it automatically. "
        f"Request {recovery_action} before deciding the next step."
    )


_ROUTERS: weakref.WeakKeyDictionary[nio.AsyncClient, DesktopResponseRouter] = weakref.WeakKeyDictionary()
_ROUTERS_LOCK = threading.Lock()


def desktop_response_router(client: nio.AsyncClient) -> DesktopResponseRouter:
    """Return the one callback router registered for this Matrix client."""
    with _ROUTERS_LOCK:
        router = _ROUTERS.get(client)
        if router is None:
            router = DesktopResponseRouter(client)
            _ROUTERS[client] = router
        return router


__all__ = [
    "DesktopRequestError",
    "DesktopResponseRouter",
    "DeviceCapabilities",
    "DeviceCapabilitiesCache",
    "desktop_response_router",
]
