"""App-owned native desktop helper lifecycle and stdio protocol."""

# Platform and optional runtime imports stay lazy so status works before desktop
# extras are installed. The action dispatcher mirrors the finite wire action set.
# ruff: noqa: C901, EM101, PLC0415, PLR0912, PLR0915, TRY003

from __future__ import annotations

import asyncio
import os
import stat
import sys
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Protocol, cast

from yarl import URL

from mindroom.desktop import macos_capture
from mindroom.desktop.account_key import desktop_account_key, is_desktop_account_key, normalize_homeserver_url
from mindroom.desktop.browser_extension_hub import BrowserExtensionHub
from mindroom.desktop.command_journal import (
    DesktopCommandJournalError,
    check_controller_binding,
    controller_journal_key,
    retire_offline_controller,
)
from mindroom.desktop.local_dashboard import local_dashboard_configuration
from mindroom.desktop.login_method import DesktopLoginMethod
from mindroom.desktop.native_config import (
    NativeBrowserConfig,
    NativeCaptureConfig,
    NativeConfigError,
    NativeControllerEntry,
    NativeDesktopConfig,
    load_native_config,
    native_config_path,
    save_native_config,
)
from mindroom.desktop.native_host_slots import (
    DesktopAccountSlot,
    DesktopAccountSlots,
    NativeBridgeRuntimeProtocol,
    saved_session_identity,
    session_conflict,
)
from mindroom.desktop.native_messaging_framing import MINDROOM_CHROME_WEB_STORE_URL
from mindroom.desktop.native_protocol import (
    MAX_NATIVE_INPUT_BYTES,
    NATIVE_PROTOCOL_VERSION,
    NativeProtocolError,
    NativeRequest,
    encode_native_message,
    native_computer_metadata,
    parse_native_request,
)
from mindroom.desktop.overlay import OverlayHost
from mindroom.desktop.shell import DesktopApprovalInterlock
from mindroom.file_locks import async_exclusive_file_lock
from mindroom.logging_config import get_logger, install_nio_log_filter

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping

    from mindroom.constants import RuntimePaths
    from mindroom.desktop.bridge import DesktopBridge
    from mindroom.desktop.bridge_session import DesktopBridgeSession, DesktopBridgeSessionDeps
    from mindroom.desktop.browser_contract import NativeBrowserProvider
    from mindroom.desktop.live_helper import LiveHelper
    from mindroom.desktop.local_browser_runtime import CDPTargetClassifications
    from mindroom.desktop.overlay import DesktopOverlay
    from mindroom.desktop.provider import LocalDesktopProvider
    from mindroom.desktop.session import DesktopMatrixSession
    from mindroom.matrix.device_identity import PinnedMatrixDevice


logger = get_logger(__name__)

_CAPABILITIES = ("observe", "control", "browser", "files", "shell", "multi_account", "overlay_v1", "live_desktop_v1")
_DEVICE_ACTIONS = frozenset(
    {
        "status",
        "dashboard_configuration",
        "request_permission",
        "inspect_browser_extension",
        "check_direct_capture",
        "install_browser_extension",
    },
)
_MAX_REGULAR_NATIVE_REQUESTS = 4
_MAX_STOP_NATIVE_REQUESTS = 1
_OUTPUT_DRAIN_TIMEOUT_SECONDS = 1.0
_OUTPUT_WRITE_CHUNK_BYTES = 65536
# Allow the bounded launchctl (5s) and lsof (10s) checks to finish, including on stdin EOF.
_DASHBOARD_LOOKUP_TIMEOUT_SECONDS = 20
_SSO_CALLBACK_TIMEOUT_SECONDS = 120
_CONFIG_EDIT_FIELDS = {
    "set_allowed_apps": {"allowed_app_ids"},
    "set_browser_config": {"browser"},
    "set_local_access": {"files", "shell"},
    "finish_setup": {"expected_session"},
}
_IMMEDIATE_NATIVE_ACTIONS = frozenset(
    {
        "status",
        # Inline replies must bypass the setup lock, including while stopping a slot.
        "set_excluded_windows",
        "overlay_event",
        "live_desktop_packet",
        "live_desktop_close",
        # Grant shares revoke's ordered lane, so a revoke sent after a grant always lands after it.
        "grant_control",
        "revoke_control",
        "decide_shell",
        "grant_shell",
        "revoke_shell",
        "kill_shell_handle",
    },
)


class _LoginHandler(Protocol):
    async def __call__(
        self,
        runtime_paths: RuntimePaths,
        parameters: dict[str, object],
        *,
        select_paths: Callable[[str, str], RuntimePaths],
        cloudflare_access: bool,
    ) -> dict[str, object]: ...


type _PairHandler = Callable[[RuntimePaths, NativeDesktopConfig, dict[str, object]], Awaitable[dict[str, object]]]
type _RuntimeFactory = Callable[[RuntimePaths, NativeDesktopConfig], NativeBridgeRuntimeProtocol]


@dataclass(frozen=True, slots=True)
class _NativeHostDependencies:
    """Replaceable effects used by portable lifecycle tests."""

    runtime_factory: _RuntimeFactory | None = None
    login: _LoginHandler | None = None
    pair: _PairHandler | None = None
    extension_hub: BrowserExtensionHub | None = None


class _NativeDesktopHost:
    """Coordinate account setup and independent local bridge runtimes."""

    def __init__(
        self,
        runtime_paths: RuntimePaths,
        *,
        helper_version: str,
        dependencies: _NativeHostDependencies | None = None,
    ) -> None:
        self._runtime_paths = runtime_paths
        self._helper_version = helper_version
        self._dependencies = dependencies or _NativeHostDependencies()
        self._setup_lock = asyncio.Lock()
        self._login_task: asyncio.Task[object] | None = None
        self._extension_start_lock = asyncio.Lock()
        self._slots = DesktopAccountSlots(runtime_paths)
        self._overlays = OverlayHost()
        self._approval_interlock = DesktopApprovalInterlock(
            prompt_visible=self._overlays.confirming,
            before_prompt=self._overlays.before_approval,
        )
        self._live: tuple[str, str, LiveHelper] | None = None
        self._emit_live: Callable[[dict[str, object]], None] | None = None
        self._cdp_instances: dict[str, CDPTargetClassifications] = {}
        self._stop_all_epoch = 0
        self._host_lock_fd: int | None = None
        self._config_mutations = 0
        self._shutting_down = False
        self._helper_stopped = False
        self._on_yield: Callable[[str, bool], None] | None = None
        if self._dependencies.extension_hub is not None:
            self._extension_hub = self._dependencies.extension_hub
            self._owns_extension_hub = False
        else:
            raw_socket = runtime_paths.env_value("MINDROOM_BROWSER_RELAY_SOCKET")
            self._extension_hub = BrowserExtensionHub(
                socket_path=Path(raw_socket).expanduser() if raw_socket else None,
            )
            self._owns_extension_hub = True

    async def _start_extension_hub(self) -> None:
        """Start the browser extension Unix socket hub so live status reflects connected browsers immediately."""
        async with self._extension_start_lock:
            if not self._extension_hub.running:
                with suppress(OSError, RuntimeError):
                    await self._extension_hub.start()

    def _add_status_change_listener(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Subscribe to live status changes such as browser extension peer connect/disconnect/pause updates."""
        return self._extension_hub.add_status_listener(callback)

    def hello(self) -> dict[str, object]:
        """Return the first process record."""
        return {
            "v": NATIVE_PROTOCOL_VERSION,
            "type": "hello",
            "protocol_version": NATIVE_PROTOCOL_VERSION,
            "helper_version": self._helper_version,
            "capabilities": list(_CAPABILITIES),
        }

    def status(self) -> dict[str, object]:
        """Return device-wide state and each account's redacted status."""
        state = "stopping" if self._shutting_down else "stopped" if self._helper_stopped else "running"
        permissions = _permission_status()
        if macos_capture.is_supported_platform():
            permissions["direct_capture_check_supported"] = True
        return {
            "device": {
                **native_computer_metadata(),
                "helper": {"state": state, "version": self._helper_version},
                "permissions": permissions,
                "extension_peer": self._extension_hub.status_summary(),
            },
            "accounts": {key: self._account_status(slot) for key, slot in sorted(self._slots.accounts.items())},
        }

    @staticmethod
    def _account_status(slot: DesktopAccountSlot) -> dict[str, object]:
        """Return one account's redacted status."""
        slot.refresh_config()
        config = slot.config
        session_state, session_identity = saved_session_identity(slot.runtime_paths)
        runtime_status = slot.runtime.status() if slot.runtime is not None else {}
        identity_error = None
        if isinstance(opened := runtime_status.get("session"), dict):
            # A running bridge keeps the session it opened, whatever a later login saved.
            session_state, session_identity = "ready", cast("dict[str, str]", opened)
        elif session_state == "ready" and not slot.session_matches(session_identity):
            session_state, session_identity = "invalid", {}
            identity_error = session_conflict()
        gui_mode = str(runtime_status.get("gui_mode", "stopped"))
        bridge_state = (
            gui_mode if gui_mode in {"stopped", "observe_only", "control", "stopping", "faulted"} else "faulted"
        )
        if slot.stop_task is not None:
            bridge_state = "stopping"
        browser_configured = bool(config and config.browser.enabled)
        primary = _primary_controller(config)
        raw_shell = runtime_status.get(
            "shell",
            {
                "enabled": bool(config and config.shell.enabled),
                "pending": None,
                "auto_approve_remaining_seconds": 0,
                "auto_approve_until_revoked": False,
                "active_request_id": None,
                "handles": [],
            },
        )
        shell_status_payload = dict(cast("dict[str, object]", raw_shell))
        shell_status_payload["ready"] = bool(shell_status_payload.get("enabled")) and bridge_state in {
            "observe_only",
            "control",
        }
        shell_status_payload["controllers"] = _shell_controllers_status(config, runtime_status)
        if isinstance(pending := shell_status_payload.get("pending"), dict):
            shell_status_payload["pending"] = {
                **pending,
                "account_key": slot.account_key,
                "homeserver": session_identity.get("homeserver"),
                "user_id": session_identity.get("user_id"),
            }
        return {
            "account_key": slot.account_key,
            "config": {
                "state": "ready" if config is not None else ("invalid" if slot.config_error else "missing"),
                "revision": config.revision if config is not None else slot.config_error_revision,
                "enabled": config.enabled if config is not None else False,
                "controller_user_id": config.controller_user_id if config is not None else None,
                "controller_device_id": config.controller_device_id if config is not None else None,
                "allowed_requester_ids": list(config.allowed_requester_ids) if config is not None else [],
                "allowed_agent_names": list(config.allowed_agent_names) if config is not None else [],
                "controllers": [
                    {
                        "controller_key": controller_journal_key(entry.controller),
                        "user_id": entry.controller.user_id,
                        "device_id": entry.controller.device_id,
                        "ed25519": entry.controller.ed25519,
                        "allowed_requester_ids": list(entry.allowed_requester_ids),
                        "allowed_agent_names": list(entry.allowed_agent_names),
                        "pairing_id": entry.pairing_id,
                    }
                    for entry in (config.controllers if config is not None else ())
                ],
                "allowed_app_ids": list(config.allowed_app_ids) if config is not None else [],
                "file_roots": [str(root) for root in config.files.roots] if config is not None else [],
                "shell_enabled": config.shell.enabled if config is not None else False,
            },
            "pairing": {
                "state": slot.pairing_state,
                "session_state": session_state,
                "homeserver": session_identity.get("homeserver"),
                "user_id": session_identity.get("user_id"),
                "device_id": session_identity.get("device_id"),
                "controller_fingerprint": primary.ed25519 if primary is not None else None,
            },
            "bridge": {
                "state": bridge_state,
                "active_action": runtime_status.get("active_action"),
                "last_error": runtime_status.get(
                    "last_error",
                    identity_error.to_payload() if identity_error else slot.config_error or slot.last_error,
                ),
            },
            "authority": {
                "control_available": bool(runtime_status.get("control_available", False)),
                "lease_remaining_seconds": runtime_status.get("lease_remaining_seconds", 0),
                "lease_expires_at_ms": runtime_status.get("lease_expires_at_ms"),
                "control_scope": runtime_status.get("control_scope", "saved_apps"),
                "controllers": _authority_controllers_status(config, runtime_status),
            },
            "shell": shell_status_payload,
            "browser": _browser_status_payload(
                config=config,
                browser_configured=browser_configured,
                browser_connected=bool(runtime_status.get("browser_connected")),
            ),
            "apps": [
                {"id": app_id, "name": app_id, "installed": None, "running": None}
                for app_id in (config.allowed_app_ids if config is not None else ())
            ],
        }

    async def handle(self, request: NativeRequest) -> dict[str, object]:
        """Execute one request and return a redacted result."""
        if request.action.startswith("live_desktop_"):
            try:
                return await self._live_request(request)
            except Exception:
                raise NativeProtocolError(
                    "live_unavailable",
                    "Live control requires one paired, authorized window and an active private share.",
                ) from None
        if request.action in _IMMEDIATE_NATIVE_ACTIONS or request.action in {
            "start",
            "stop",
            "dashboard_configuration",
            "inspect_browser_extension",
            "check_direct_capture",
        }:
            return await self._handle_guarded(request)
        async with self._setup_lock:
            self._require_available()
            return await self._handle_guarded(request)

    async def _live_request(self, request: NativeRequest) -> dict[str, object]:
        self._require_available()
        account, params = _split_account_key(request.parameters)
        share = _required_text(params, "share_id")
        emit = self._emit_live
        if not account or emit is None:
            raise ValueError
        if request.action == "live_desktop_open":
            from mindroom.desktop.live_helper import LiveHelper

            if self._live is not None:
                raise ValueError
            slot = self._slots.resolve(account)
            runtime = slot.runtime

            def active() -> bool:
                return (
                    not self._shutting_down
                    and slot.runtime is runtime
                    and not slot.stop_task
                    and not slot.startup_task
                    and sum(item.active for item in self._slots.accounts.values()) == 1
                )

            if not isinstance(runtime, _NativeBridgeRuntime) or not active():
                raise ValueError
            bridge = runtime.live_bridge()

            def send(packet: str | None) -> None:
                if not self._live or self._live[2] is not helper:
                    return
                message: dict[str, object] = {"v": 2, "account_key": account, "share_id": share}
                if packet is None:
                    self._live = None
                    message["type"] = "live_desktop_closed"
                else:
                    message.update(type="live_desktop_packet", packet=packet)
                emit(message)

            helper = LiveHelper(bridge, params, send, active=active)
            self._live = account, share, helper
            await helper.open()
        elif self._live and self._live[:2] == (account, share):
            helper = self._live[2]
            if request.action == "live_desktop_close":
                _expect_keys(params, {"share_id"})
                helper.close()
            elif request.action == "live_desktop_packet":
                _expect_keys(params, {"share_id", "packet"})
                packet = params["packet"]
                if not isinstance(packet, str) or not 0 < len(packet) <= 12_000:
                    helper.close()
                    raise ValueError
                helper.packet(packet)
            else:
                raise ValueError
        else:
            raise ValueError
        return {}

    def _require_available(self) -> None:
        if self._shutting_down:
            raise NativeProtocolError("not_running", "The native desktop helper is shutting down.")

    async def _handle_guarded(self, request: NativeRequest) -> dict[str, object]:
        action, parameters = request.action, request.parameters
        slot: DesktopAccountSlot | None = None
        try:
            if action in {"set_excluded_windows", "overlay_event"}:
                # Already validated by the v2 parser. Accept orderOut even after its slot stops.
                if action == "overlay_event":
                    self._overlays.event(str(parameters["account_key"]), cast("dict[str, object]", parameters["event"]))
                else:
                    windows = cast("list[int]", parameters["window_ids"])
                    self._overlays.windows(
                        frozenset(windows),
                        interactive=frozenset(cast("list[int]", parameters.get("interactive_window_ids", windows))),
                        available=parameters["overlay_available"] is True,
                    )
                    if not self._overlays.available and self._live:
                        self._live[2].close()
                return {}
            if action in _DEVICE_ACTIONS:
                return await self._dispatch_device(action, parameters)
            if action == "stop" and _optional_bool(parameters, "all"):
                _expect_keys(parameters, {"all"})
                await self._stop_all()
                return {"status": self.status()}
            account_key, parameters = _split_account_key(parameters)
            if action == "login":
                return await self._login_account(account_key, parameters)
            if account_key is None:
                raise NativeProtocolError("account_key_required", "Specify account_key for this desktop action.")  # noqa: TRY301
            if action == "start":
                _expect_keys(parameters, set())
                return await self._start_account(account_key)
            create = action == "upsert_controller"
            slot = self._slots.resolve(account_key, create=create)
            result = await self._dispatch_account(slot, action, parameters)
            return {**result, "status": self.status()}
        except NativeProtocolError:
            raise
        except NativeConfigError as exc:
            raise NativeProtocolError(exc.code, str(exc)) from exc
        except ValueError as exc:
            raise NativeProtocolError("invalid_request", str(exc)) from exc
        except Exception as exc:
            error = NativeProtocolError(
                "internal_error",
                str(exc) or "Native desktop operation failed.",
                recovery="Retry the operation or restart the helper.",
                retryable=True,
            )
            if slot is not None:
                slot.last_error = error.to_payload()
            raise error from exc

    async def _dispatch_device(self, action: str, parameters: dict[str, object]) -> dict[str, object]:
        if action == "status":
            _expect_keys(parameters, set())
            return {"status": self.status()}
        if action == "dashboard_configuration":
            _expect_keys(parameters, set())
            # The port-owner check runs launchctl and lsof; the bridge tasks share this loop.
            try:
                async with asyncio.timeout(_DASHBOARD_LOOKUP_TIMEOUT_SECONDS):
                    return await asyncio.to_thread(local_dashboard_configuration, self._runtime_paths)
            except TimeoutError as exc:
                raise NativeProtocolError(
                    "dashboard_unavailable",
                    "The local dashboard lookup timed out.",
                    retryable=True,
                ) from exc
        if action == "inspect_browser_extension":
            from mindroom.desktop.browser_extension_install import inspect_browser_extension

            _expect_keys(parameters, set())
            return {"installation": await asyncio.to_thread(inspect_browser_extension)}
        if action == "check_direct_capture":
            _expect_keys(parameters, set())
            self._require_available()
            if self._helper_stopped:
                raise NativeProtocolError("not_running", "The native desktop helper has stopped.")
            await _check_direct_capture()
            return {}
        if action == "install_browser_extension":
            from mindroom.desktop.browser_extension_install import install_browser_extension

            _expect_keys(parameters, set())
            installed = await asyncio.to_thread(install_browser_extension)
            return {"installation": installed.inspection, "status": self.status()}
        if action == "request_permission":
            _expect_keys(parameters, {"permission"})
            permission = parameters.get("permission")
            if permission not in {"accessibility", "screen_recording"}:
                raise NativeProtocolError("invalid_request", "Permission must be accessibility or screen_recording.")
            try:
                _request_permission(str(permission))
            except NativeProtocolError:
                raise
            except Exception as exc:
                raise NativeProtocolError(
                    "permission_missing",
                    str(exc) or "macOS could not request the desktop permission.",
                    recovery="Open System Settings > Privacy & Security and grant the permission.",
                ) from exc
            return {"status": self.status()}
        raise NativeProtocolError("invalid_request", "Native desktop action is unsupported.")

    async def _dispatch_account(
        self,
        slot: DesktopAccountSlot,
        action: str,
        parameters: dict[str, object],
    ) -> dict[str, object]:
        if slot.startup_task is not None and action not in _IMMEDIATE_NATIVE_ACTIONS and action != "stop":
            raise NativeProtocolError("busy", "Wait for the desktop bridge to start, or stop it and retry.")
        slot.refresh_config()
        if action == "upsert_controller":
            await self._upsert_controller(slot, parameters)
        elif action == "remove_controller":
            await self._remove_controller(slot, parameters)
        elif action in _CONFIG_EDIT_FIELDS:
            await self._edit_account_config(slot, action, parameters)
        elif action == "pair":
            return await self._pair_account(slot, parameters)
        elif action == "stop":
            _allow_keys(parameters, {"all"})
            await self._stop_slots([slot])
        elif action in _IMMEDIATE_NATIVE_ACTIONS:
            _dispatch_authority(slot, action, parameters)
        elif action == "browser_connect":
            await self._connect_account_browser(slot, parameters)
        elif action == "browser_disconnect":
            _expect_keys(parameters, set())
            await slot.require_runtime().disconnect_browser()
        else:
            raise NativeProtocolError("invalid_request", "Native desktop action is unsupported.")
        return {}

    async def _edit_account_config(
        self,
        slot: DesktopAccountSlot,
        action: str,
        parameters: dict[str, object],
    ) -> None:
        _expect_keys(parameters, {"expected_revision", *_CONFIG_EDIT_FIELDS[action]})
        if slot.runtime is not None:
            raise NativeProtocolError("busy", "Stop the desktop bridge before changing its configuration.")
        with self._host_lock_guard():
            slot.refresh_config()
            if action == "set_allowed_apps" and slot.config is None:
                raise NativeProtocolError("invalid_request", "Complete desktop setup before saving app access.")
            current = slot.require_config()
            if action == "set_allowed_apps":
                config = current.with_allowed_apps(parameters.get("allowed_app_ids"))
            elif action == "set_local_access":
                config = current.with_local_access(parameters.get("files"), parameters.get("shell"))
            elif action == "set_browser_config":
                config = current.with_browser_config(parameters.get("browser"))
            else:  # finish_setup
                config = replace(current, enabled=True)
            if config.controllers:
                _check_controller_journal(slot)
            revision = _required_int(parameters, "expected_revision", minimum=0)
            if action == "finish_setup":
                await _save_reviewed_setup(slot, config, revision, parameters.get("expected_session"))
            else:
                _save_slot_config(slot, config, revision)
        slot.last_error = None

    async def _upsert_controller(self, slot: DesktopAccountSlot, parameters: dict[str, object]) -> None:
        _expect_keys(
            parameters,
            {"expected_revision", "controller", "allowed_requester_ids", "allowed_agent_names"},
        )
        with self._host_lock_guard():
            if slot.stop_task is not None:
                raise NativeProtocolError("invalid_request", "The desktop bridge is stopping.")
            slot.refresh_config()
            expected_revision = _required_int(parameters, "expected_revision", minimum=0)
            entry = NativeControllerEntry.from_payload(
                {
                    "controller": parameters.get("controller"),
                    "allowed_requester_ids": parameters.get("allowed_requester_ids"),
                    "allowed_agent_names": parameters.get("allowed_agent_names"),
                },
            )
            _check_controller_journal(slot)
            current = slot.config
            if current is None:
                legacy = self._slots.legacy_setup_preferences(slot, entry)
                current = NativeDesktopConfig(
                    revision=slot.config_error_revision,
                    enabled=False,
                    allowed_app_ids=(),
                    capture=legacy.capture if legacy is not None else NativeCaptureConfig(),
                    browser=legacy.browser if legacy is not None else NativeBrowserConfig(),
                )
            updated = current.with_upserted_controller(entry)
            if expected_revision != updated.revision:
                raise NativeProtocolError(
                    "revision_conflict",
                    "Native desktop configuration changed; reload it and try again.",
                )
            runtime = slot.runtime
            if runtime is not None:
                try:
                    await runtime.verify_controller(entry)
                except NativeProtocolError:
                    raise
                except Exception as exc:
                    raise NativeProtocolError(
                        "controller_verification_failed",
                        str(exc) or "Could not verify the controller device on Matrix.",
                        recovery="Check that the controller device exists and matches the pinned key, then retry.",
                        retryable=True,
                    ) from exc
            # Stop may have finished while verification was awaiting the old runtime.
            if slot.stop_task is not None or slot.runtime is not runtime:
                raise NativeProtocolError("invalid_request", "The desktop bridge is stopping.")
            if runtime is not None:
                runtime.require_controller_upsert_allowed()
            key = controller_journal_key(entry.controller)
            if _find_controller(current, key) is None:
                if runtime is None:
                    retire_offline_controller(slot.runtime_paths.storage_root, key)
                else:
                    runtime.retire_controller(key)
            saved = _save_slot_config(slot, updated, expected_revision)
            if runtime is not None:
                runtime.update_controllers(saved)
        slot.last_error = None
        self._slots.accounts[slot.account_key] = slot

    async def _remove_controller(self, slot: DesktopAccountSlot, parameters: dict[str, object]) -> None:
        _expect_keys(parameters, {"expected_revision", "controller_key"})
        with self._host_lock_guard():
            slot.refresh_config()
            expected_revision = _required_int(parameters, "expected_revision", minimum=0)
            removed_key = _required_text(parameters, "controller_key")
            current = slot.require_config()
            entry = _find_controller(current, removed_key)
            if entry is None:
                raise NativeProtocolError("invalid_request", "Native desktop controller was not found.")
            updated = current.with_removed_controller(entry.controller)
            saved = _save_slot_config(slot, updated, expected_revision)
            runtime = slot.runtime
            if runtime is None or runtime.update_controllers(saved) is None:
                retire_offline_controller(slot.runtime_paths.storage_root, removed_key)
            if not saved.controllers:
                slot.pairing_state = "unpaired"
                await self._stop_slots([slot])
        slot.last_error = None

    async def _pair_account(self, slot: DesktopAccountSlot, parameters: dict[str, object]) -> dict[str, object]:
        config = slot.require_config()
        _allow_keys(parameters, {"code", "cloudflare_access", "expected_revision", "controller_key"})
        code = _required_text(parameters, "code")
        _optional_bool(parameters, "cloudflare_access")
        controller_key = _optional_text(parameters, "controller_key")
        if "expected_revision" in parameters:
            expected_revision = _required_int(parameters, "expected_revision", minimum=0)
            if expected_revision != config.revision:
                raise NativeProtocolError(
                    "revision_conflict",
                    "Desktop configuration changed; review setup and retry pairing.",
                )
        target_entry = _resolve_pair_controller(config, controller_key)
        runtime = slot.runtime
        if runtime is None:
            slot.require_matching_session()
        slot.pairing_state = "claiming"
        try:
            if self._dependencies.pair is not None:
                result = await self._dependencies.pair(slot.runtime_paths, config, parameters)
            elif runtime is not None:
                claimed = await runtime.pair_controller(target_entry.controller, code=code)
                result = _pair_result(
                    code=code,
                    verification=claimed["verification"],
                    device_id=claimed["device_id"],
                    device_ed25519=claimed["device_ed25519"],
                    entry=target_entry,
                )
            else:
                result = await _pair(
                    slot.runtime_paths,
                    config,
                    parameters,
                    entry=target_entry,
                )
        except Exception as exc:
            slot.pairing_state = "invalid"
            if isinstance(exc, NativeProtocolError):
                raise
            raise NativeProtocolError(
                "pairing_failed",
                str(exc) or "Desktop pairing failed.",
                recovery="Generate a fresh pairing code in the same agent chat and retry.",
                retryable=True,
            ) from exc
        slot.pairing_state = "awaiting_chat_confirmation"
        return result

    async def _connect_account_browser(self, slot: DesktopAccountSlot, parameters: dict[str, object]) -> None:
        _expect_keys(parameters, set())
        config = slot.require_config()
        if not config.browser.enabled:
            raise NativeProtocolError(
                "browser_unavailable",
                "Browser integration is disabled.",
                recovery="Enable browser integration in Desktop Control.",
            )
        if not _browser_runtime_available(config):
            recovery = (
                "Install Playwright (`uv pip install playwright`)."
                if config.browser.mode == "extension"
                else "Install Playwright (`uv pip install playwright && uv run playwright install chromium`) "
                "or configure a Chromium executable path."
            )
            raise NativeProtocolError(
                "browser_unavailable",
                "The browser automation runtime is missing.",
                recovery=recovery,
            )
        if config.browser.mode == "extension":
            await self._start_extension_hub()
        runtime = slot.require_runtime()
        try:
            await runtime.connect_browser()
        except Exception as exc:
            recovery = (
                "Run `mindroom desktop install-browser-extension` to register the local host. "
                f"Install MindRoom Browser Control from the Chrome Web Store ({MINDROOM_CHROME_WEB_STORE_URL}) "
                "or load the unpacked extension, then ensure it is not paused and retry."
                if config.browser.mode == "extension"
                else "Check the configured browser mode and endpoint, then retry."
            )
            raise NativeProtocolError(
                "browser_unavailable",
                str(exc) or "Browser connection failed.",
                recovery=recovery,
                retryable=True,
            ) from exc

    async def _login_account(self, account_key: str | None, parameters: dict[str, object]) -> dict[str, object]:
        _allow_keys(
            parameters,
            {"homeserver", "user_id", "method", "password", "login_token", "sso_idp", "replace", "cloudflare_access"},
        )
        cloudflare_access = _optional_bool(parameters, "cloudflare_access")
        homeserver = _required_text(parameters, "homeserver")
        user_id = _optional_text(parameters, "user_id")
        if user_id is None:
            normalize_homeserver_url(homeserver)
        expected_key = desktop_account_key(homeserver, user_id) if user_id is not None else account_key
        if account_key is not None and expected_key != account_key:
            raise NativeProtocolError("invalid_request", "account_key does not match the requested Matrix account.")
        replace_existing = _optional_bool(parameters, "replace")

        with self._host_lock_guard():
            slot = self._slots.resolve(expected_key, create=True) if expected_key is not None else None
            if slot is not None:
                _check_login_destination(slot, replace_existing=replace_existing)

            def select_paths(homeserver: str, user_id: str) -> RuntimePaths:
                nonlocal slot
                actual_key = desktop_account_key(homeserver, user_id)
                if expected_key is not None and actual_key != expected_key:
                    raise NativeProtocolError("invalid_request", "Matrix login returned a different desktop account.")
                if slot is None:
                    slot = self._slots.resolve(actual_key, create=True)
                _check_login_destination(slot, replace_existing=replace_existing)
                return slot.runtime_paths

            login = self._dependencies.login or _login
            self._login_task = asyncio.current_task()
            try:
                details = await login(
                    self._runtime_paths,
                    parameters,
                    select_paths=select_paths,
                    cloudflare_access=cloudflare_access,
                )
            except (NativeConfigError, NativeProtocolError):
                raise
            except Exception as exc:
                raise NativeProtocolError(
                    "login_failed",
                    str(exc) or "Desktop Matrix login failed.",
                    recovery="Check the account, homeserver, and login method, then retry.",
                    retryable=True,
                ) from exc
            finally:
                self._login_task = None
            if slot is None:
                raise RuntimeError("Matrix login did not select an account destination.")
            self._slots.accounts[slot.account_key] = slot
            slot.pairing_state = "unpaired"
        return {**_redacted_identity(details), "account_key": slot.account_key, "status": self.status()}

    async def _start_account(self, account_key: str) -> dict[str, object]:
        epoch = self._stop_all_epoch
        # Reserve the slot against setup edits, then release the lock before Matrix or browser startup.
        async with self._setup_lock:
            self._require_available()
            if epoch != self._stop_all_epoch:
                raise NativeProtocolError("not_running", "Desktop bridge startup was stopped.")
            slot = self._slots.resolve(account_key)
            task = self._begin_slot_start(slot)
        try:
            await task
        except asyncio.CancelledError as exc:
            raise NativeProtocolError("not_running", "Desktop bridge startup was stopped.") from exc
        if epoch != self._stop_all_epoch or slot.runtime is None or slot.stop_task is not None:
            raise NativeProtocolError("not_running", "Desktop bridge startup was stopped.")
        return {"status": self.status()}

    def _begin_slot_start(self, slot: DesktopAccountSlot) -> asyncio.Task[None]:
        def on_yield(yielding: bool) -> None:
            if self._on_yield is not None:
                self._on_yield(slot.account_key, yielding)

        async def start() -> None:
            try:
                if config.browser.enabled and config.browser.mode == "extension":
                    await self._start_extension_hub()
                slot.require_matching_session()
                runtime = (
                    self._dependencies.runtime_factory(slot.runtime_paths, config)
                    if self._dependencies.runtime_factory is not None
                    else _NativeBridgeRuntime(
                        slot.runtime_paths,
                        config,
                        extension_hub=self._extension_hub,
                        cdp_instances=self._cdp_instances,
                        approval_interlock=self._approval_interlock,
                        on_foreground_yield_changed=on_yield,
                        overlay_factory=lambda provider: self._overlays.attach(slot.account_key, provider),
                    )
                )
                await runtime.start()
                slot.runtime = runtime
                if slot.stop_task is not None:
                    runtime.fence()
            except NativeProtocolError:
                raise
            except Exception as exc:
                from mindroom.desktop.startup_errors import desktop_startup_error

                raise desktop_startup_error(exc) from exc

        # Serialize the authoritative read with setup edits by another helper.
        with self._host_lock_guard():
            slot.refresh_config()
            config = slot.require_config()
            if not config.enabled:
                raise NativeProtocolError("configuration_missing", "Enable Desktop Control before starting.")
            if not config.has_local_capability:
                raise NativeProtocolError(
                    "configuration_missing",
                    "Select and save at least one local capability before starting.",
                )
            if slot.active:
                raise NativeProtocolError("already_running", "The desktop bridge is already running.")
            self._helper_stopped = False
            slot.startup_task = asyncio.create_task(start(), name="native_desktop_start")
            # Also runs if Stop All cancels the task before its coroutine first executes.
            slot.startup_task.add_done_callback(lambda task: self._slot_start_finished(slot, task))
            return slot.startup_task

    def _slot_start_finished(self, slot: DesktopAccountSlot, task: asyncio.Task[None]) -> None:
        if slot.startup_task is task:
            slot.startup_task = None
            self._release_host_lock_if_idle()

    def _begin_slot_stop(self, slot: DesktopAccountSlot) -> asyncio.Task[None] | None:
        if slot.stop_task is not None or not slot.active:
            return slot.stop_task
        startup = slot.startup_task
        if startup is not None and not startup.cancelling():
            startup.cancel()
        if slot.runtime is not None:
            slot.runtime.fence()

        async def drain() -> None:
            try:
                if startup is not None:
                    await asyncio.gather(startup, return_exceptions=True)
                if slot.runtime is not None:
                    await slot.runtime.stop()
            finally:
                slot.runtime = None
                slot.stop_task = None
                self._release_host_lock_if_idle()

        slot.stop_task = asyncio.create_task(drain(), name="native_desktop_stop")
        return slot.stop_task

    async def _stop_all(self) -> None:
        # Admission and the whole fence are atomic on the event loop: neither yields before registering/cancelling tasks.
        self._stop_all_epoch += 1
        await self._stop_slots(self._slots.accounts.values())

    async def _stop_slots(self, slots: Iterable[DesktopAccountSlot]) -> None:
        # Fence every account before yielding the event loop to any of their drain tasks.
        tasks = [task for slot in slots if (task := self._begin_slot_stop(slot)) is not None]
        for result in await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True)):
            if isinstance(result, BaseException):
                raise result

    async def shutdown(self) -> None:
        """Fence all slots immediately, then drain before closing the device hub."""
        self._shutting_down = True
        if self._live:
            self._live[2].close()
        if self._login_task is not None and not self._login_task.cancelling():
            self._login_task.cancel()
        try:
            await self._stop_all()
        finally:
            try:
                async with self._setup_lock, self._extension_start_lock:
                    if self._owns_extension_hub:
                        await self._extension_hub.stop()
            finally:
                self._helper_stopped = True
                self._shutting_down = False
                self._release_host_lock_if_idle()

    def _ensure_host_lock(self) -> None:
        if self._host_lock_fd is None:
            self._host_lock_fd = _acquire_host_lock(self._runtime_paths.storage_root)

    @contextmanager
    def _host_lock_guard(self) -> Iterator[None]:
        self._ensure_host_lock()
        self._config_mutations += 1
        try:
            yield
        finally:
            self._config_mutations -= 1
            self._release_host_lock_if_idle()

    def _release_host_lock_if_idle(self) -> None:
        if self._config_mutations or any(slot.active for slot in self._slots.accounts.values()):
            return
        if self._shutting_down:
            return  # Shutdown retains ownership through the final hub close.
        lock_fd, self._host_lock_fd = self._host_lock_fd, None
        _release_host_lock(lock_fd)


def _dispatch_authority(slot: DesktopAccountSlot, action: str, parameters: dict[str, object]) -> None:
    """Apply immediate, ordered control and shell decisions without yielding."""
    if action == "grant_control":
        # The whole computer is granted only until revoked; a duration grants only the saved apps.
        grant_params, controller_key = _optional_controller_key(parameters)
        computer = (
            grant_params == {"until_revoked": True, "scope": "computer"} and grant_params["until_revoked"] is True
        )
        if not computer:
            _expect_keys(grant_params, {"duration_seconds"})
        try:
            slot.require_runtime().grant_control(
                None if computer else _required_int(grant_params, "duration_seconds", minimum=60, maximum=3600),
                computer=computer,
                controller_key=controller_key,
            )
        except ValueError as exc:
            raise NativeProtocolError("control_denied", str(exc)) from exc
        return
    if action == "revoke_control":
        revoke_params, controller_key = _optional_controller_key(parameters)
        _expect_keys(revoke_params, set())
        try:
            slot.require_runtime().revoke_control(controller_key=controller_key)
        except ValueError as exc:
            raise NativeProtocolError("control_denied", str(exc)) from exc
        return
    if action == "decide_shell":
        # The legacy field name is an alias, never a fallback to a controller's request ID.
        id_key = "approval_id" if "approval_id" in parameters else "command_id"
        _expect_keys(
            parameters,
            {id_key, "approved", "auto_approve_seconds"} | ({"auto_approve_until_revoked"} & set(parameters)),
        )
        approval_id = _required_text(parameters, id_key)
        approved = parameters.get("approved")
        if not isinstance(approved, bool):
            raise NativeProtocolError("invalid_request", "Native desktop approved must be a boolean.")
        auto_approve_seconds = _required_int(parameters, "auto_approve_seconds", minimum=0, maximum=3600)
        auto_approve_until_revoked = _optional_bool(parameters, "auto_approve_until_revoked")
        if (
            0 < auto_approve_seconds < 60
            or ((auto_approve_seconds or auto_approve_until_revoked) and not approved)
            or (auto_approve_seconds and auto_approve_until_revoked)
        ):
            raise NativeProtocolError(
                "invalid_request",
                "Native desktop auto-approval must be 60 through 3600 seconds or until revoked, "
                "chosen only with approval.",
            )
        runtime = slot.require_runtime()
        try:
            runtime.decide_shell(
                approval_id,
                approved=approved,
                auto_approve_seconds=auto_approve_seconds,
                auto_approve_until_revoked=auto_approve_until_revoked,
            )
        except ValueError as exc:
            raise NativeProtocolError("shell_denied", str(exc)) from exc
        return
    if action == "grant_shell":
        grant_params, controller_key = _optional_controller_key(parameters)
        if set(grant_params) == {"until_revoked"} and grant_params["until_revoked"] is True:
            duration_seconds = None
        elif set(grant_params) == {"duration_seconds"}:
            duration_seconds = _required_int(grant_params, "duration_seconds", minimum=60, maximum=3600)
        else:
            raise NativeProtocolError(
                "invalid_request",
                "Native desktop grant_shell needs exactly duration_seconds or until_revoked: true.",
            )
        runtime = slot.require_runtime()
        try:
            runtime.grant_shell(
                duration_seconds,
                until_revoked=duration_seconds is None,
                controller_key=controller_key,
            )
        except ValueError as exc:
            raise NativeProtocolError("shell_denied", str(exc)) from exc
        return
    if action == "revoke_shell":
        revoke_params, controller_key = _optional_controller_key(parameters)
        _expect_keys(revoke_params, set())
        runtime = slot.require_runtime()
        try:
            runtime.revoke_shell(controller_key=controller_key)
        except ValueError as exc:
            raise NativeProtocolError("shell_denied", str(exc)) from exc
        return
    if action == "kill_shell_handle":
        _expect_keys(parameters, {"handle"})
        handle = _required_text(parameters, "handle")
        runtime = slot.require_runtime()
        try:
            runtime.kill_shell_handle(handle)
        except ValueError as exc:
            raise NativeProtocolError("shell_denied", str(exc)) from exc
        return
    raise NativeProtocolError("invalid_request", "Native desktop action is unsupported.")


def _split_account_key(parameters: dict[str, object]) -> tuple[str | None, dict[str, object]]:
    if "account_key" not in parameters:
        return None, parameters
    params = parameters.copy()
    account_key = params.pop("account_key")
    if not is_desktop_account_key(account_key):
        raise NativeProtocolError("invalid_request", "account_key must contain exactly 64 lowercase hex characters.")
    return account_key, params


def _check_controller_journal(slot: DesktopAccountSlot) -> None:
    try:
        check_controller_binding(slot.runtime_paths.storage_root)
    except DesktopCommandJournalError as exc:
        raise NativeProtocolError("invalid_request", str(exc)) from exc


async def _save_reviewed_setup(
    slot: DesktopAccountSlot,
    config: NativeDesktopConfig,
    revision: int,
    expected_session_raw: object,
) -> None:
    from mindroom.desktop.session import desktop_session_path

    if not isinstance(expected_session_raw, dict):
        raise NativeProtocolError("invalid_request", "Expected desktop session must be a JSON object.")
    expected_session = cast("dict[str, object]", expected_session_raw)
    _expect_keys(expected_session, {"homeserver", "user_id", "device_id"})
    for key in expected_session:
        _required_text(expected_session, key)
    async with async_exclusive_file_lock(desktop_session_path(slot.runtime_paths).with_suffix(".lock")):
        session_state, session_identity = saved_session_identity(slot.runtime_paths)
        if session_state != "ready":
            raise NativeProtocolError("session_missing", "Sign in to a saved Matrix session before finishing setup.")
        if session_identity != expected_session or not slot.session_matches(session_identity):
            raise NativeProtocolError("session_conflict", "The saved Matrix session changed; review setup and retry.")
        _save_slot_config(slot, config, revision)


def _save_slot_config(slot: DesktopAccountSlot, config: NativeDesktopConfig, revision: int) -> NativeDesktopConfig:
    slot.config = save_native_config(
        native_config_path(slot.runtime_paths.storage_root),
        config,
        expected_revision=revision,
    )
    return slot.config


class _NativeBridgeRuntime:
    """Run one Desktop bridge session for the app, recording a worker failure for its status."""

    def __init__(
        self,
        runtime_paths: RuntimePaths,
        config: NativeDesktopConfig,
        deps: DesktopBridgeSessionDeps | None = None,
        *,
        extension_hub: BrowserExtensionHub | None = None,
        approval_interlock: DesktopApprovalInterlock | None = None,
        on_foreground_yield_changed: Callable[[bool], None] | None = None,
        overlay_factory: Callable[[LocalDesktopProvider], DesktopOverlay] | None = None,
        cdp_instances: dict[str, CDPTargetClassifications] | None = None,
    ) -> None:
        self._runtime_paths, self._config = runtime_paths, config
        self._deps = deps
        self._extension_hub = extension_hub
        self._cdp_instances = cdp_instances
        self._overlay_factory = overlay_factory
        self._approval_interlock = approval_interlock
        self._on_foreground_yield_changed = on_foreground_yield_changed
        self._session: DesktopBridgeSession | None = None
        self._opened_session: dict[str, str] = {}
        self._supervisor: asyncio.Task[None] | None = None
        self._fault: str | None = None

    async def start(self) -> None:
        """Open one observe-only bridge session."""
        from mindroom.desktop.bridge_session import start_desktop_bridge_session
        from mindroom.desktop.session import desktop_session_path, load_desktop_session

        session = load_desktop_session(desktop_session_path(self._runtime_paths))
        http_headers = _native_http_headers(
            self._runtime_paths,
            session.homeserver,
            cloudflare_access=session.cloudflare_access,
        )
        self._opened_session = {
            "homeserver": session.homeserver,
            "user_id": session.user_id,
            "device_id": session.device_id,
        }
        self._session = await start_desktop_bridge_session(
            self._config,
            session,
            runtime_paths=self._runtime_paths,
            http_headers=http_headers,
            extension_hub=self._extension_hub,
            cdp_instances=self._cdp_instances,
            approval_interlock=self._approval_interlock,
            on_foreground_yield_changed=self._on_foreground_yield_changed,
            overlay_factory=self._overlay_factory,
            deps=self._deps,
        )
        self._supervisor = asyncio.create_task(self._supervise(self._session), name="native_desktop_supervisor")

    def fence(self) -> None:
        """End authority synchronously before draining any runtime."""
        if self._session is not None:
            self._session.bridge.fence()

    async def stop(self) -> None:
        """Fence admission, drain the active action, and close resources; a requested stop is never a fault."""
        self.fence()
        if self._supervisor is not None:
            self._supervisor.cancel()
        try:
            if self._session is not None:
                # The close is shared, so this also waits for a close the cancelled supervisor began.
                await self._session.close()
        finally:
            if self._supervisor is not None:
                await asyncio.gather(self._supervisor, return_exceptions=True)

    def status(self) -> dict[str, object]:
        """Return current local bridge authority; a fault shows once the failed bridge has drained."""
        session = self._live_session()
        if session is not None:
            browser = session.browser
            return {
                **session.bridge.local_status(),
                "browser_connected": bool(browser is not None and getattr(browser, "running", False)),
                "session": self._opened_session,
            }
        if self._fault is not None:
            return {
                "gui_mode": "faulted",
                "control_available": False,
                "lease_remaining_seconds": 0,
                "lease_expires_at_ms": None,
                "active_action": None,
                "last_error": NativeProtocolError(
                    "internal_error",
                    self._fault,
                    recovery="Stop and restart the desktop bridge.",
                    retryable=True,
                ).to_payload(),
                "browser_connected": False,
            }
        return {"gui_mode": "stopped", "control_available": False, "browser_connected": False}

    def grant_control(
        self,
        duration_seconds: int | None = None,
        *,
        computer: bool = False,
        controller_key: str | None = None,
    ) -> dict[str, object]:
        """Grant a bounded lease over the saved apps, or control of the whole computer until revoked or stopped."""
        return self._required_bridge().grant_local_control(
            duration_seconds,
            computer=computer,
            controller_key=controller_key,
        )

    def revoke_control(self, *, controller_key: str | None = None) -> dict[str, object]:
        """Revoke new local control actions."""
        return self._required_bridge().revoke_local_control(controller_key=controller_key)

    def decide_shell(
        self,
        approval_id: str,
        *,
        approved: bool,
        auto_approve_seconds: int,
        auto_approve_until_revoked: bool = False,
    ) -> dict[str, object]:
        """Approve or deny one exact pending command locally."""
        return self._required_bridge().decide_local_shell(
            approval_id,
            approved=approved,
            auto_approve_seconds=auto_approve_seconds,
            auto_approve_until_revoked=auto_approve_until_revoked,
        )

    def grant_shell(
        self,
        duration_seconds: int | None = None,
        *,
        until_revoked: bool = False,
        controller_key: str | None = None,
    ) -> dict[str, object]:
        """Enable local auto-approval for a bounded duration or until revoked or stopped."""
        return self._required_bridge().grant_local_shell(
            duration_seconds,
            until_revoked=until_revoked,
            controller_key=controller_key,
        )

    def revoke_shell(self, *, controller_key: str | None = None) -> dict[str, object]:
        """Revoke local shell authority and kill handles for one or all controllers."""
        return self._required_bridge().revoke_local_shell(controller_key=controller_key)

    def kill_shell_handle(self, handle: str) -> dict[str, object]:
        """Kill one handle from any caller; its owner's check reports it killed."""
        return self._required_bridge().kill_local_shell_handle(handle)

    async def verify_controller(self, entry: NativeControllerEntry) -> None:
        """Verify one pinned controller device if a Matrix client is still running."""
        if (session := self._live_session()) is not None:
            await session.verify_controller(entry.controller)

    def require_controller_upsert_allowed(self) -> None:
        """Check the bridge fence after verification, before changing saved state."""
        if (session := self._live_session()) is not None:
            session.bridge.require_controller_upsert_allowed()

    def retire_controller(self, controller_key: str) -> None:
        """Retire residual work before publishing a new pairing of this pin."""
        if (session := self._live_session()) is not None:
            session.bridge.retire_controller(controller_key)
        else:
            retire_offline_controller(self._runtime_paths.storage_root, controller_key)

    def update_controllers(self, config: NativeDesktopConfig) -> dict[str, object] | None:
        """Hot-reload live controllers, or return None once the journal is no longer open."""
        self._config = config
        session = self._live_session()
        return session.update_controllers(config) if session is not None else None

    # The coordinator calls these methods through NativeBridgeRuntimeProtocol.
    async def pair_controller(self, controller: PinnedMatrixDevice, *, code: str) -> dict[str, str]:  # privata: ignore
        """Claim one pairing against a pinned controller using this live bridge's Matrix client."""
        from mindroom.desktop.pairing_client import send_desktop_pairing_claim_on_client
        from mindroom.desktop.session import client_ed25519_fingerprint

        client = self._required_bridge().client
        verification = await send_desktop_pairing_claim_on_client(client, controller, code=code)
        return {
            "verification": verification,
            "device_id": self._opened_session.get("device_id") or str(client.device_id or ""),
            "device_ed25519": client_ed25519_fingerprint(client),
        }

    async def connect_browser(self) -> None:  # privata: ignore
        """Connect the configured local browser integration."""
        await self._required_browser().connect_locally()

    async def disconnect_browser(self) -> None:  # privata: ignore
        """Disconnect the configured local browser integration without stopping Matrix."""
        await self._required_browser().disconnect_locally()

    def _live_session(self) -> DesktopBridgeSession | None:
        return self._session if self._session is not None and self._session.live else None

    def _required_session(self) -> DesktopBridgeSession:
        session = self._live_session()
        if session is None:
            raise ValueError("The desktop bridge is not running.")
        return session

    def live_bridge(self) -> DesktopBridge:
        """Bind cancellation to the exact helper UI; never enable actions on headless hosts."""
        bridge = self._required_bridge()
        overlay = bridge.overlay
        if overlay is None or not overlay.host.available:
            raise ValueError
        bridge.live_overlay_cancel = lambda session: overlay.cancel(session_id=session)
        return bridge

    def _required_bridge(self) -> DesktopBridge:
        return self._required_session().bridge

    def _required_browser(self) -> NativeBrowserProvider:
        session = self._live_session()
        if session is None or session.browser is None:
            raise ValueError("Browser integration is not configured.")
        return session.browser

    async def _supervise(self, session: DesktopBridgeSession) -> None:
        from mindroom.desktop.bridge_session import first_worker_exit

        self._fault = str(await first_worker_exit(session.workers))
        await session.close()


def _check_login_destination(slot: DesktopAccountSlot, *, replace_existing: bool) -> None:
    from mindroom.desktop.session import desktop_session_path

    if slot.active:
        raise NativeProtocolError("busy", "Stop the desktop bridge before replacing its Matrix session.")
    session_path = desktop_session_path(slot.runtime_paths)
    try:
        session_mode = session_path.lstat().st_mode
    except FileNotFoundError:
        session_mode = None
    if session_mode is not None:
        if not replace_existing:
            raise NativeProtocolError(
                "login_failed",
                "A desktop Matrix session already exists.",
                recovery="Choose Replace session only when creating a new device.",
            )
        if not stat.S_ISREG(session_mode):
            raise NativeProtocolError(
                "login_failed",
                "The saved Matrix session path is not a regular file.",
                recovery="Move the directory, link, or special file aside before signing in again.",
            )


async def _login(
    runtime_paths: RuntimePaths,
    parameters: dict[str, object],
    *,
    select_paths: Callable[[str, str], RuntimePaths],
    cloudflare_access: bool,
) -> dict[str, object]:
    from mindroom.desktop.session import (
        client_ed25519_fingerprint,
        desktop_session_path,
        login_desktop_client,
        resolve_desktop_login_method,
        save_desktop_session,
    )

    homeserver = _required_text(parameters, "homeserver")
    user_id = _optional_text(parameters, "user_id")
    try:
        requested = DesktopLoginMethod(str(parameters.get("method", "auto")))
    except ValueError as exc:
        raise NativeProtocolError("invalid_request", "Login method must be auto, password, or sso.") from exc
    http_headers = _native_http_headers(runtime_paths, homeserver, cloudflare_access=cloudflare_access)
    method = await resolve_desktop_login_method(
        requested,
        homeserver=homeserver,
        runtime_paths=runtime_paths,
        http_headers=http_headers,
    )
    password, login_token = _optional_text(parameters, "password"), _optional_text(parameters, "login_token")
    if method is DesktopLoginMethod.PASSWORD:
        if user_id is None or password is None or login_token is not None:
            raise NativeProtocolError("invalid_request", "Password login requires user_id and password only.")
    else:
        if password is not None:
            raise NativeProtocolError("invalid_request", "SSO login does not accept a password.")
        if login_token is None:
            login_token = await _wait_for_sso_callback(homeserver, idp_id=_optional_text(parameters, "sso_idp"))
    destination: RuntimePaths | None = None

    def authenticated(session: DesktopMatrixSession) -> RuntimePaths:
        nonlocal destination
        destination = select_paths(session.homeserver, session.user_id)
        return destination

    owner, session = await login_desktop_client(
        homeserver=homeserver,
        user_id=user_id,
        password=password,
        login_token=login_token,
        runtime_paths=runtime_paths,
        http_headers=http_headers,
        cloudflare_access=cloudflare_access,
        select_paths=authenticated,
    )
    try:
        target_paths = destination if destination is not None else select_paths(session.homeserver, session.user_id)
        save_desktop_session(desktop_session_path(target_paths), session)
        return {
            "homeserver": session.homeserver,
            "user_id": session.user_id,
            "device_id": session.device_id,
            "ed25519": client_ed25519_fingerprint(owner.client),
        }
    finally:
        await owner.close()


async def _wait_for_sso_callback(homeserver: str, *, idp_id: str | None) -> str:
    from mindroom.desktop.sso import SsoCallbackReceiver

    with SsoCallbackReceiver() as receiver:
        worker = asyncio.create_task(
            asyncio.to_thread(
                receiver.receive_login_token,
                homeserver,
                open_browser=True,
                announce=lambda message: print(message, file=sys.stderr, flush=True),
                idp_id=idp_id,
                background_browser=True,
            ),
        )
        try:
            async with asyncio.timeout(_SSO_CALLBACK_TIMEOUT_SECONDS):
                return await asyncio.shield(worker)
        except TimeoutError as exc:
            raise NativeProtocolError(
                "login_failed",
                "Matrix SSO sign-in timed out.",
                recovery="Start a new sign-in and finish it in your browser.",
                retryable=True,
            ) from exc
        finally:
            # Do not close the listener or unlock setup until the worker releases its accepted socket.
            receiver.cancel()
            drained = asyncio.gather(worker, return_exceptions=True)
            cancelled = False
            while not drained.done():
                try:
                    await asyncio.shield(drained)
                except asyncio.CancelledError:
                    cancelled = True
            if cancelled:
                raise asyncio.CancelledError


async def _pair(
    runtime_paths: RuntimePaths,
    config: NativeDesktopConfig,
    parameters: dict[str, object],
    *,
    entry: NativeControllerEntry,
) -> dict[str, object]:
    from mindroom.desktop.pairing_client import send_desktop_pairing_claim
    from mindroom.desktop.session import (
        client_ed25519_fingerprint,
        desktop_session_path,
        load_desktop_session,
        open_desktop_client,
        save_desktop_session,
    )

    code = _required_text(parameters, "code")
    cloudflare_access = _optional_bool(parameters, "cloudflare_access")
    session_path = desktop_session_path(runtime_paths)
    session = load_desktop_session(session_path)
    http_headers = _native_http_headers(
        runtime_paths,
        session.homeserver,
        cloudflare_access=cloudflare_access or session.cloudflare_access,
    )
    owner = await open_desktop_client(session, runtime_paths=runtime_paths, http_headers=http_headers)
    try:
        if "expected_revision" in parameters:
            try:
                current_config = load_native_config(native_config_path(runtime_paths.storage_root))
            except NativeConfigError as exc:
                raise NativeProtocolError(
                    "revision_conflict",
                    "Desktop configuration changed; review setup and retry pairing.",
                ) from exc
            if current_config != config:
                raise NativeProtocolError(
                    "revision_conflict",
                    "Desktop configuration changed; review setup and retry pairing.",
                )
        verification = await send_desktop_pairing_claim(owner, entry.controller, code=code)
        device_ed25519 = client_ed25519_fingerprint(owner.client)
        if cloudflare_access and not session.cloudflare_access:
            save_desktop_session(session_path, replace(session, cloudflare_access=True), expected_session=session)
        return _pair_result(
            code=code,
            verification=verification,
            device_id=session.device_id,
            device_ed25519=device_ed25519,
            entry=entry,
        )
    finally:
        await owner.close()


class _NativeOutputWriter:
    """Write protocol records in order without blocking the loop on a pipe or socket."""

    def __init__(
        self,
        output_stream: BinaryIO,
        *,
        loop: asyncio.AbstractEventLoop,
        on_drained: Callable[[], None],
        on_broken: Callable[[], None],
    ) -> None:
        self._stream = output_stream
        self._loop = loop
        self._on_drained = on_drained
        self._on_broken = on_broken
        self._fd: int | None = None
        self._was_blocking = True
        self._buffer = bytearray()
        self._writer_registered = False
        self._broken = False
        self._closing = False
        self._drained = asyncio.Event()
        self._drained.set()

        if os.name == "nt":
            return
        try:
            fd = output_stream.fileno()
            mode = os.fstat(fd).st_mode
        except (AttributeError, OSError, ValueError):  # Includes io.UnsupportedOperation from BytesIO.
            return
        if not (stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)):
            return
        try:
            output_stream.flush()  # Keep any earlier buffered bytes ahead of raw writes.
            self._was_blocking = os.get_blocking(fd)
            os.set_blocking(fd, False)
        except OSError:
            self._mark_broken()
            return
        self._fd = fd

    @property
    def broken(self) -> bool:
        """Whether an output error has stopped all further writes."""
        return self._broken

    @property
    def stalled(self) -> bool:
        """Whether the pipe has unwritten bytes queued."""
        return bool(self._buffer)

    def write(self, data: bytes) -> None:
        """Write or enqueue a frame, preserving its order relative to earlier frames."""
        if self._broken or not data:
            return
        if self._fd is None:
            try:
                self._stream.write(data)
                self._stream.flush()
            except OSError:
                self._mark_broken()
            return
        self._buffer.extend(data)
        self._drained.clear()
        if not self._writer_registered:
            self._flush()

    def _flush(self) -> None:
        fd = self._fd
        assert fd is not None
        while self._buffer and not self._broken:
            try:
                written = os.write(fd, memoryview(self._buffer)[:_OUTPUT_WRITE_CHUNK_BYTES])
            except BlockingIOError:
                if not self._writer_registered:
                    self._loop.add_writer(fd, self._flush)
                    self._writer_registered = True
                return
            except OSError:
                self._mark_broken()
                return
            if written <= 0:
                self._mark_broken()
                return
            del self._buffer[:written]
        was_pending = self._writer_registered
        self._remove_writer()
        self._drained.set()
        if was_pending and not self._closing:
            self._on_drained()

    def _remove_writer(self) -> None:
        if self._fd is not None and self._writer_registered:
            self._loop.remove_writer(self._fd)
            self._writer_registered = False

    def _mark_broken(self) -> None:
        self._remove_writer()
        self._buffer.clear()
        self._broken = True
        self._drained.set()
        self._on_broken()
        logger.debug("Native desktop output is no longer writable")

    async def aclose(self, *, drain: bool) -> None:
        """Optionally drain queued frames within a deadline, then restore the fd."""
        self._closing = True
        try:
            if drain and self._fd is not None and not self._broken and self._buffer:
                self._flush()
                if self._buffer and not self._broken:
                    with suppress(TimeoutError):
                        await asyncio.wait_for(self._drained.wait(), timeout=_OUTPUT_DRAIN_TIMEOUT_SECONDS)
        finally:
            self._remove_writer()
            if self._fd is not None:
                with suppress(OSError):
                    os.set_blocking(self._fd, self._was_blocking)


async def _serve_native_stream(
    host: _NativeDesktopHost,
    *,
    input_stream: BinaryIO,
    output_stream: BinaryIO,
) -> None:
    """Serve bounded NDJSON until stdin closes or stdout can no longer carry Stop status."""
    serving = asyncio.current_task()
    assert serving is not None
    reading: asyncio.Task[bytes] | None = None
    shutdown: asyncio.Task[None] | None = None

    def begin_shutdown() -> asyncio.Task[None]:
        nonlocal shutdown
        if shutdown is None:
            shutdown = asyncio.create_task(host.shutdown(), name="native_desktop_shutdown")
            # Losing the pipe is not proof of orderOut. Keep the input fence and exclusions through drain.
            host._overlays.disconnect()
        return shutdown

    def output_broken() -> None:
        # A write can fail from a loop callback while stdin is idle or only a partial record has arrived.
        begin_shutdown()
        if reading is not None:
            reading.cancel()

    sequence = 0
    last_status = ""
    status_changed = asyncio.Event()
    output = _NativeOutputWriter(
        output_stream,
        loop=asyncio.get_running_loop(),
        on_drained=status_changed.set,
        on_broken=output_broken,
    )

    def emit(payload: dict[str, object]) -> None:
        output.write(encode_native_message(payload))

    pending_yields: dict[str, bool] = {}

    def emit_yield(account_key: str, yielding: bool) -> None:
        # Coalesce by account while the output pipe is full, like the status watcher.
        if output.stalled:
            pending_yields[account_key] = yielding
            return
        pending_yields.pop(account_key, None)
        emit(
            {
                "v": NATIVE_PROTOCOL_VERSION,
                "type": "foreground_yield",
                "account_key": account_key,
                "yielding": yielding,
            },
        )

    def emit_overlay(payload: dict[str, object]) -> bool:
        # Never add new work behind a stalled pipe. Withdrawals are bounded by outstanding requests.
        command = cast("dict[str, object]", payload["command"])
        if output.broken or (output.stalled and command["type"] not in {"clear", "confirm_cancel"}):
            return False
        emit(payload)
        return not output.broken

    def emit_status_if_changed() -> None:
        nonlocal last_status, sequence
        for key, yielding in list(pending_yields.items()):
            emit_yield(key, yielding)
        if output.stalled or output.broken:
            # The drain callback will ask for fresh status instead of queuing snapshots.
            return
        status = host.status()
        rendered = repr(status)
        if rendered == last_status:
            return
        last_status = rendered
        sequence += 1
        emit({"v": NATIVE_PROTOCOL_VERSION, "type": "status", "sequence": sequence, "status": status})

    async def watch_status() -> None:
        while True:
            with suppress(TimeoutError):
                await asyncio.wait_for(status_changed.wait(), timeout=1.0)
            status_changed.clear()
            emit_status_if_changed()

    def respond_error(request_id: str | None, error: NativeProtocolError, *, version: int) -> None:
        emit(
            {
                "v": version,
                "type": "response",
                "request_id": request_id,
                "ok": False,
                "error": error.to_payload(),
            },
        )

    async def answer(request: NativeRequest) -> None:
        try:
            result = await host.handle(request)
            emit(
                {
                    "v": request.version,
                    "type": "response",
                    "request_id": request.request_id,
                    "ok": True,
                    "result": result,
                },
            )
            if request.action not in {"status", "live_desktop_packet"}:
                emit_status_if_changed()
        except NativeProtocolError as exc:
            respond_error(request.request_id, exc, version=request.version)

    reached_eof = False
    try:
        if not output.broken:
            await host._start_extension_hub()
        host._on_yield = emit_yield
        host._overlays.emit = None if output.broken else emit_overlay
        host._emit_live = emit
        emit(host.hello())
        emit_status_if_changed()
        unsubscribe_status = host._add_status_change_listener(status_changed.set)
        watcher = asyncio.create_task(watch_status(), name="native_desktop_status")
        regular_tasks: set[asyncio.Task[None]] = set()
        dashboard_tasks: set[asyncio.Task[None]] = set()
        stop_tasks: set[asyncio.Task[None]] = set()
        stop_all_tasks: set[asyncio.Task[None]] = set()

        try:
            while not output.broken:
                reading = asyncio.create_task(_read_native_line(input_stream))
                try:
                    line = await reading
                except asyncio.CancelledError:
                    if not output.broken or serving.cancelling():
                        raise
                    break
                if output.broken or not line:
                    break
                try:
                    request = parse_native_request(line.rstrip(b"\r\n"))
                except NativeProtocolError as exc:
                    respond_error(exc.request_id, exc, version=exc.response_version)
                    continue
                if request.action in _IMMEDIATE_NATIVE_ACTIONS:
                    await answer(request)
                    continue
                if request.action == "stop":
                    tasks = stop_all_tasks if request.parameters.get("all") is True else stop_tasks
                    limit = _MAX_STOP_NATIVE_REQUESTS
                elif request.action == "dashboard_configuration":
                    # An independent read-only lookup must neither wait for setup nor delay stop/revoke admission.
                    tasks, limit = dashboard_tasks, 1
                else:
                    tasks, limit = regular_tasks, _MAX_REGULAR_NATIVE_REQUESTS
                if len(tasks) >= limit:
                    respond_error(
                        request.request_id,
                        NativeProtocolError(
                            "busy",
                            "The native desktop helper is handling its maximum number of local requests.",
                            recovery="Wait for the current operation to finish, then retry.",
                            retryable=True,
                        ),
                        version=request.version,
                    )
                    continue
                task = asyncio.create_task(answer(request), name=f"native_desktop_request_{request.action}")
                tasks.add(task)
                task.add_done_callback(tasks.discard)
                await asyncio.sleep(0)
            reached_eof = not output.broken
        finally:
            draining = begin_shutdown()
            # One-shot dashboard callers close stdin before reading the reply. Keep that bounded read
            # alive on normal EOF, while shutdown starts fencing and cancelling other work immediately.
            for task in regular_tasks if reached_eof else regular_tasks | dashboard_tasks:
                task.cancel()
            try:
                await asyncio.gather(
                    *regular_tasks,
                    *dashboard_tasks,
                    *stop_tasks,
                    *stop_all_tasks,
                    return_exceptions=True,
                )
            finally:
                unsubscribe_status()
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
                await draining
                host._overlays.windows(frozenset(), available=False)
    except asyncio.CancelledError:
        reached_eof = False  # Cancellation during shutdown must not start an output drain.
        raise
    finally:
        host._on_yield = None
        host._emit_live = None
        host._overlays.emit = None
        await output.aclose(drain=reached_eof)


async def _read_native_line(input_stream: BinaryIO) -> bytes:
    """Read one record and drain the remainder of an oversized line."""
    line = await asyncio.to_thread(input_stream.readline, MAX_NATIVE_INPUT_BYTES + 2)
    if len(line) <= MAX_NATIVE_INPUT_BYTES or line.endswith(b"\n"):
        return line
    while chunk := await asyncio.to_thread(input_stream.readline, MAX_NATIVE_INPUT_BYTES + 2):
        if chunk.endswith(b"\n"):
            break
    return line


async def run_native_stdio(runtime_paths: RuntimePaths, *, helper_version: str) -> None:
    """Run the packaged helper over inherited standard streams."""
    protocol_output = sys.stdout.buffer
    sys.stdout = sys.stderr
    install_nio_log_filter()
    await _serve_native_stream(
        _NativeDesktopHost(runtime_paths, helper_version=helper_version),
        input_stream=sys.stdin.buffer,
        output_stream=protocol_output,
    )


def _primary_controller(config: NativeDesktopConfig | None) -> PinnedMatrixDevice | None:
    return config.controllers[0].controller if config is not None and config.controllers else None


def _resolve_pair_controller(config: NativeDesktopConfig, controller_key: str | None) -> NativeControllerEntry:
    if controller_key is None:
        if not config.controllers:
            raise NativeProtocolError(
                "configuration_missing",
                "Native desktop configuration has no paired controllers.",
            )
        return config.controllers[0]
    entry = _find_controller(config, controller_key)
    if entry is None:
        raise NativeProtocolError("invalid_request", "Unknown desktop controller.")
    return entry


def _find_controller(config: NativeDesktopConfig, key: str) -> NativeControllerEntry | None:
    return next((entry for entry in config.controllers if controller_journal_key(entry.controller) == key), None)


def _pair_result(
    *,
    code: str,
    verification: str,
    device_id: str,
    device_ed25519: str,
    entry: NativeControllerEntry,
) -> dict[str, object]:
    result: dict[str, object] = {
        "verification": verification,
        "confirmation_command": f"!desktop confirm {code} {verification}",
        "device_id": device_id,
        "device_ed25519": device_ed25519,
    }
    if len(entry.allowed_agent_names) == 1:
        result["agent_confirmation_command"] = f"!desktop confirm {entry.allowed_agent_names[0]} {code} {verification}"
    return result


def _authority_controllers_status(
    config: NativeDesktopConfig | None,
    runtime_status: dict[str, object],
) -> dict[str, dict[str, object]]:
    live = runtime_status.get("controllers")
    if isinstance(live, dict):
        return {
            str(key): {
                "control_available": bool(entry.get("control_available", False)),
                "control_scope": entry.get("control_scope", "saved_apps"),
                "lease_remaining_seconds": entry.get("lease_remaining_seconds", 0),
                "lease_expires_at_ms": entry.get("lease_expires_at_ms"),
            }
            for key, entry in live.items()
            if isinstance(entry, dict)
        }
    return {
        controller_journal_key(entry.controller): {
            "control_available": False,
            "control_scope": "saved_apps",
            "lease_remaining_seconds": 0,
            "lease_expires_at_ms": None,
        }
        for entry in (config.controllers if config is not None else ())
    }


def _shell_controllers_status(
    config: NativeDesktopConfig | None,
    runtime_status: dict[str, object],
) -> dict[str, dict[str, object]]:
    live = runtime_status.get("controllers")
    if isinstance(live, dict):
        result: dict[str, dict[str, object]] = {}
        for key, entry in live.items():
            shell_entry = entry.get("shell") if isinstance(entry, dict) else None
            if isinstance(shell_entry, dict):
                result[str(key)] = {
                    "auto_approve_remaining_seconds": shell_entry.get("auto_approve_remaining_seconds", 0),
                    "auto_approve_until_revoked": bool(shell_entry.get("auto_approve_until_revoked", False)),
                }
        if result or not (config and config.controllers):
            return result
    return {
        controller_journal_key(entry.controller): {
            "auto_approve_remaining_seconds": 0,
            "auto_approve_until_revoked": False,
        }
        for entry in (config.controllers if config is not None else ())
    }


def _optional_controller_key(parameters: dict[str, object]) -> tuple[dict[str, object], str | None]:
    if "controller_key" not in parameters:
        return parameters, None
    controller_key = _required_text(parameters, "controller_key")
    return {key: value for key, value in parameters.items() if key != "controller_key"}, controller_key


async def _check_direct_capture() -> None:
    try:
        if macos_capture.is_supported_platform():
            await macos_capture.check_direct_capture(lambda: _permission_status()["gui_permissions_ready"] is True)
            return
    except PermissionError:
        raise NativeProtocolError(
            "permission_missing",
            "Grant Accessibility and Screen Recording before checking.",
        ) from None
    except TimeoutError:
        raise NativeProtocolError("direct_capture_check_timeout", "The macOS direct capture check timed out.") from None
    except Exception:
        raise NativeProtocolError("direct_capture_check_failed", "The macOS direct capture check failed.") from None
    raise NativeProtocolError("direct_capture_check_unavailable", "Direct capture checks require macOS 14 or later.")


def _permission_status() -> dict[str, object]:
    unknown = {"state": "unknown", "can_request": sys.platform == "darwin", "recovery": None}
    if sys.platform != "darwin":
        return {
            "accessibility": unknown.copy(),
            "screen_recording": unknown.copy(),
            "gui_permissions_ready": False,
        }
    try:
        import ApplicationServices
        import Quartz

        accessibility = bool(ApplicationServices.AXIsProcessTrusted())  # ty: ignore[missing-attribute]
        screen_recording = bool(Quartz.CGPreflightScreenCaptureAccess())  # ty: ignore[missing-attribute]
    except (ImportError, AttributeError):
        return {
            "accessibility": unknown.copy(),
            "screen_recording": unknown.copy(),
            "gui_permissions_ready": False,
        }
    return {
        "accessibility": {
            "state": "granted" if accessibility else "missing",
            "can_request": True,
            "recovery": None if accessibility else "Grant Accessibility in System Settings > Privacy & Security.",
        },
        "screen_recording": {
            "state": "granted" if screen_recording else "missing",
            "can_request": True,
            "recovery": None if screen_recording else "Grant Screen Recording in System Settings > Privacy & Security.",
        },
        "gui_permissions_ready": accessibility and screen_recording,
    }


def _request_permission(permission: str) -> None:
    if sys.platform != "darwin":
        raise NativeProtocolError("permission_missing", "Desktop permissions are available only on macOS.")
    if permission == "accessibility":
        import ApplicationServices

        ApplicationServices.AXIsProcessTrustedWithOptions(  # ty: ignore[missing-attribute]
            {ApplicationServices.kAXTrustedCheckOptionPrompt: True},  # ty: ignore[missing-attribute]
        )
    else:
        import Quartz

        Quartz.CGRequestScreenCaptureAccess()  # ty: ignore[missing-attribute]


def _browser_runtime_available(config: NativeDesktopConfig | None) -> bool:
    """Tell status and browser connection whether the selected integration is installed."""
    from mindroom.desktop.local_browser_runtime import is_playwright_installed, local_browser_runtime_available

    if config is None:
        return is_playwright_installed()
    return local_browser_runtime_available(config.browser)


def _browser_status_payload(
    *,
    config: NativeDesktopConfig | None,
    browser_configured: bool,
    browser_connected: bool,
) -> dict[str, object]:
    browser_mode = config.browser.mode if config else "extension"
    extension_state = (
        "connected"
        if browser_configured and browser_connected
        else ("disconnected" if browser_configured else "disabled")
    )
    return {
        "configured": browser_configured,
        "mode": browser_mode,
        "stable_targeting": True,
        "cdp_url": config.browser.cdp_url if config else None,
        "profile_dir": str(config.browser.profile_dir) if config and config.browser.profile_dir else None,
        "allow_private_networks": config.browser.allow_private_networks if config else False,
        "allow_loopback": config.browser.allow_loopback if config else False,
        "executable_path": str(config.browser.executable_path) if config and config.browser.executable_path else None,
        "runtime": "available" if _browser_runtime_available(config) else "missing",
        "extension": extension_state,
        "reconnect_token_configured": False,
        "last_error": None,
    }


def _expect_keys(parameters: dict[str, object], allowed: set[str]) -> None:
    if set(parameters) != allowed:
        raise NativeProtocolError("invalid_request", "Action parameters are missing or unsupported.")


def _allow_keys(parameters: dict[str, object], allowed: set[str]) -> None:
    if set(parameters) - allowed:
        raise NativeProtocolError("invalid_request", "Action parameters contain unsupported fields.")


def _required_text(parameters: dict[str, object], key: str) -> str:
    value = parameters.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        raise NativeProtocolError("invalid_request", f"Native desktop {key} must be non-empty text.")
    return value


def _optional_text(parameters: dict[str, object], key: str) -> str | None:
    return None if parameters.get(key) is None else _required_text(parameters, key)


def _optional_bool(parameters: dict[str, object], key: str) -> bool:
    value = parameters.get(key, False)
    if not isinstance(value, bool):
        raise NativeProtocolError("invalid_request", f"Native desktop {key} must be a boolean.")
    return value


def _required_int(parameters: dict[str, object], key: str, *, minimum: int, maximum: int | None = None) -> int:
    value = parameters.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        raise NativeProtocolError("invalid_request", f"Native desktop {key} is outside its allowed range.")
    return value


def _redacted_identity(details: dict[str, object]) -> dict[str, object]:
    return {key: details[key] for key in ("homeserver", "user_id", "device_id", "ed25519") if key in details}


def _native_http_headers(
    runtime_paths: RuntimePaths,
    homeserver: str,
    *,
    cloudflare_access: bool,
) -> Mapping[str, str] | None:
    from mindroom.desktop.session import desktop_http_headers

    path = runtime_paths.env_value("MINDROOM_DESKTOP_MATRIX_HTTP_HEADERS_FILE")
    origin = runtime_paths.env_value("MINDROOM_DESKTOP_MATRIX_HTTP_HEADERS_ORIGIN")
    # The device configuration, never the login request or a saved account, selects the trusted origin.
    # Compare via the same parser the transport uses, including the effective default port.
    scoped_path = None
    if path and not (origin and origin.strip()):
        logger.warning(
            "Ignoring MINDROOM_DESKTOP_MATRIX_HTTP_HEADERS_FILE because "
            "MINDROOM_DESKTOP_MATRIX_HTTP_HEADERS_ORIGIN is not configured.",
        )
    elif path and origin:
        trusted, target = URL(origin.strip()), URL(homeserver)
        if (
            trusted.scheme in {"http", "https"}
            and trusted.raw_host
            and (trusted.scheme, trusted.raw_host, trusted.port) == (target.scheme, target.raw_host, target.port)
        ):
            scoped_path = Path(path)
    return desktop_http_headers(homeserver, scoped_path, cloudflare_access=cloudflare_access)


if sys.platform == "win32":
    import msvcrt

    def _try_lock_host_fd(fd: int) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except PermissionError:
            return False
        return True

    def _unlock_host_fd(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    try:
        import fcntl
    except ImportError:  # pragma: no cover - non-POSIX fallback

        def _try_lock_host_fd(fd: int) -> bool:  # noqa: ARG001
            return True

        def _unlock_host_fd(fd: int) -> None:  # noqa: ARG001
            return None

    else:

        def _try_lock_host_fd(fd: int) -> bool:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

        def _unlock_host_fd(fd: int) -> None:
            fcntl.flock(fd, fcntl.LOCK_UN)


def _host_lock_path(storage_root: Path) -> Path:
    return storage_root / "desktop_bridge" / "host.lock"


def _acquire_host_lock(storage_root: Path) -> int:
    lock_path = _host_lock_path(storage_root)
    lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":
        lock_path.parent.chmod(0o700)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(lock_path, flags, 0o600)
    locked = False
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise NativeProtocolError("invalid_request", "Native desktop host lock path must be a regular file.")
        if not _try_lock_host_fd(fd):
            raise NativeProtocolError(
                "already_running",
                "Another MindRoom app or CLI bridge is already running Desktop access for this storage path.",
                recovery="Stop Computer Access in the other MindRoom app or terminal bridge and try again.",
            )
        if os.name != "nt":
            os.fchmod(fd, 0o600)
        locked = True
        return fd
    finally:
        if not locked:
            os.close(fd)


def _release_host_lock(fd: int | None) -> None:
    if fd is None:
        return
    try:
        _unlock_host_fd(fd)
    finally:
        os.close(fd)


@contextmanager
def desktop_host_lock(storage_root: Path) -> Iterator[None]:
    """Acquire and hold ``host.lock`` exclusively for one running Desktop host or CLI bridge."""
    fd = _acquire_host_lock(storage_root)
    try:
        yield
    finally:
        _release_host_lock(fd)


__all__ = [
    "desktop_host_lock",
    "run_native_stdio",
]
