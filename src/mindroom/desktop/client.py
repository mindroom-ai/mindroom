"""Cloud-side request/response client for one Matrix desktop device."""

from __future__ import annotations

import asyncio
import threading
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

from nio import AuthenticatedToDeviceEvent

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


@dataclass(frozen=True, slots=True)
class _PendingDesktopResponse:
    target: PinnedMatrixDevice
    session_id: str
    action: str
    future: asyncio.Future[DesktopResponse]
    handle: str | None = None


class DesktopResponseRouter:
    """Correlate authenticated desktop responses arriving on one live Matrix client."""

    def __init__(self, client: nio.AsyncClient) -> None:
        self._client_ref = weakref.ref(client)
        self._pending: dict[str, _PendingDesktopResponse] = {}
        self._send_locks: dict[PinnedMatrixDevice, asyncio.Lock] = {}
        client.add_to_device_callback(self.on_to_device_event, AuthenticatedToDeviceEvent)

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
        if any(
            entry.target == target and _actions_conflict(entry.action, entry.handle, command.action, handle)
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
                    return await future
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


__all__ = ["DesktopRequestError", "DesktopResponseRouter", "desktop_response_router"]
