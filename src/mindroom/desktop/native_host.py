"""App-owned native desktop helper lifecycle and stdio protocol."""

# Platform and optional runtime imports stay lazy so status works before desktop
# extras are installed. The action dispatcher mirrors the finite wire action set.
# ruff: noqa: C901, EM101, PLC0415, PLR0911, PLR0912, PLR0915, TRY003

from __future__ import annotations

import asyncio
import logging
import os
import stat
import sys
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, cast

from yarl import URL

from mindroom.desktop.account_key import desktop_account_key, is_desktop_account_key, normalize_homeserver_url
from mindroom.desktop.browser_extension_hub import BrowserExtensionHub
from mindroom.desktop.command_journal import (
    DesktopCommandJournalError,
    check_controller_binding,
    controller_journal_key,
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
    merge_single_controller_update,
    native_config_path,
    new_pairing_id,
    save_native_config,
)
from mindroom.desktop.native_host_slots import (
    DesktopAccountSlot,
    DesktopAccountSlots,
    NativeBridgeRuntimeProtocol,
    browser_runtime_available,
    saved_session_identity,
)
from mindroom.desktop.native_protocol import (
    MAX_NATIVE_INPUT_BYTES,
    NATIVE_PROTOCOL_VERSION,
    NativeProtocolError,
    NativeRequest,
    encode_native_message,
    parse_native_request,
)
from mindroom.desktop.protocol import DesktopSetupDescriptor
from mindroom.desktop.shell import DesktopApprovalInterlock
from mindroom.file_locks import async_exclusive_file_lock

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Mapping

    from mindroom.constants import RuntimePaths
    from mindroom.desktop.bridge import DesktopBridge
    from mindroom.desktop.bridge_session import DesktopBridgeSession, DesktopBridgeSessionDeps
    from mindroom.desktop.browser_contract import BrowserProvider
    from mindroom.desktop.session import DesktopMatrixSession
    from mindroom.matrix.device_identity import PinnedMatrixDevice


logger = logging.getLogger(__name__)

_CAPABILITIES = ("observe", "control", "browser", "files", "shell", "multi_account")
_DEVICE_ACTIONS = frozenset({"status", "dashboard_configuration", "import_setup", "request_permission"})
_MAX_REGULAR_NATIVE_REQUESTS = 4
_MAX_STOP_NATIVE_REQUESTS = 1
_IMMEDIATE_NATIVE_ACTIONS = frozenset(
    {
        "status",
        "dashboard_configuration",
        # Grant shares revoke's ordered lane, so a revoke sent after a grant always lands after it.
        "grant_control",
        "revoke_control",
        "decide_shell",
        "grant_shell",
        "revoke_shell",
        "kill_shell_handle",
    },
)


type _LoginHandler = Callable[[RuntimePaths, dict[str, object]], Awaitable[dict[str, object]]]
type _PairHandler = Callable[[RuntimePaths, NativeDesktopConfig, dict[str, object]], Awaitable[dict[str, object]]]
type _RuntimeFactory = Callable[[RuntimePaths, NativeDesktopConfig], NativeBridgeRuntimeProtocol]


@dataclass(frozen=True, slots=True)
class NativeHostDependencies:
    """Replaceable effects used by portable lifecycle tests."""

    runtime_factory: _RuntimeFactory | None = None
    login: _LoginHandler | None = None
    pair: _PairHandler | None = None
    extension_hub: BrowserExtensionHub | None = None


class NativeDesktopHost:
    """Coordinate account setup and independent local bridge runtimes."""

    def __init__(
        self,
        runtime_paths: RuntimePaths,
        *,
        helper_version: str,
        dependencies: NativeHostDependencies | None = None,
    ) -> None:
        self._runtime_paths = runtime_paths
        self._helper_version = helper_version
        self._dependencies = dependencies or NativeHostDependencies()
        self._setup_lock = asyncio.Lock()
        self._extension_start_lock = asyncio.Lock()
        self._slots = DesktopAccountSlots(runtime_paths)
        self._approval_interlock = DesktopApprovalInterlock()
        self._stop_all_epoch = 0
        self._host_lock_fd: int | None = None
        self._config_mutations = 0
        self._shutting_down = False
        self._helper_stopped = False
        if self._dependencies.extension_hub is not None:
            self._extension_hub = self._dependencies.extension_hub
            self._owns_extension_hub = False
        else:
            raw_socket = runtime_paths.env_value("MINDROOM_BROWSER_RELAY_SOCKET")
            self._extension_hub = BrowserExtensionHub(
                socket_path=Path(raw_socket).expanduser() if raw_socket else None,
            )
            self._owns_extension_hub = True

    @property
    def _runtime(self) -> NativeBridgeRuntimeProtocol | None:
        return self._slots.primary().runtime

    @_runtime.setter
    def _runtime(self, runtime: NativeBridgeRuntimeProtocol | None) -> None:
        self._slots.primary().runtime = runtime

    @property
    def extension_hub(self) -> BrowserExtensionHub:
        """Return the process-lifetime browser extension hub owned by this host."""
        return self._extension_hub

    async def start_extension_hub(self) -> None:
        """Start the browser extension Unix socket hub so live status reflects connected browsers immediately."""
        async with self._extension_start_lock:
            if not self._extension_hub.running:
                with suppress(OSError, RuntimeError):
                    await self._extension_hub.start()

    def add_status_change_listener(self, callback: Callable[[], None]) -> Callable[[], None]:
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
        """Project per-account status with a deterministic legacy-compatible primary."""
        self._slots.discover_legacy_identity()
        extension_summary = self._extension_hub.status_summary()
        accounts = {
            key: {"account_key": key, **slot.status(extension_summary)}
            for key, slot in sorted(self._slots.accounts.items())
        }
        primary = self._slots.primary()
        top_level = (
            {key: value for key, value in accounts[primary.account_key].items() if key != "account_key"}
            if primary.account_key is not None
            else primary.status(extension_summary)
        )
        state = "stopping" if self._shutting_down else "stopped" if self._helper_stopped else primary.state
        helper = {"state": state, "version": self._helper_version}
        permissions = _permission_status()
        return {
            **top_level,
            "helper": helper,
            "permissions": permissions,
            "capabilities": list(_CAPABILITIES),
            "device": {
                "helper": helper,
                "permissions": permissions,
                "extension_peer": extension_summary,
                "legacy_unclaimed": self._slots.has_unclaimed_legacy(),
            },
            "accounts": accounts,
        }

    async def handle(self, request: NativeRequest) -> dict[str, object]:
        """Execute one request and return a redacted result."""
        if request.action in _IMMEDIATE_NATIVE_ACTIONS or request.action in {"start", "stop"}:
            return await self._handle_guarded(request)
        async with self._setup_lock:
            self._require_available()
            return await self._handle_guarded(request)

    def _require_available(self) -> None:
        if self._shutting_down:
            raise NativeProtocolError("not_running", "The native desktop helper is shutting down.")

    async def _handle_guarded(self, request: NativeRequest) -> dict[str, object]:
        action, parameters = request.action, request.parameters
        slot: DesktopAccountSlot | None = None
        try:
            if action in _DEVICE_ACTIONS:
                return await self._dispatch_device(action, parameters)
            if action == "start":
                return await self._start_account(parameters)
            account_key, parameters = _split_account_key(parameters)
            self._slots.discover_legacy_identity()
            if action == "login":
                return await self._login_account(account_key, parameters)
            if action == "stop" and _optional_bool(parameters, "all"):
                _expect_keys(parameters, {"all"})
                await self._stop_all(account_key)
                return {"status": self.status()}
            create = action in {"configure", "upsert_controller"}
            legacy = False
            if action == "remove_controller" and "legacy" in parameters:
                legacy = _optional_bool(parameters, "legacy")
                parameters = {key: value for key, value in parameters.items() if key != "legacy"}
            if legacy:
                slot = self._slots.resolve_legacy_for_revocation(account_key)
            else:
                slot = self._slots.resolve(account_key, create=create)
            # Only publish a new keyed config after the first save succeeds.
            result = await self._dispatch_account(slot, action, parameters)
            if create and account_key is not None and slot is not self._slots.legacy:
                self._slots.bind(slot, account_key)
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
            return await asyncio.to_thread(local_dashboard_configuration, self._runtime_paths)
        if action == "import_setup":
            _expect_keys(parameters, {"descriptor"})
            return DesktopSetupDescriptor.from_content(parameters.get("descriptor")).to_content()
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
        if action in {"configure", "set_allowed_apps", "set_browser_config", "set_local_access", "finish_setup"}:
            edited_keys = {
                "configure": {"config"},
                "set_allowed_apps": {"allowed_app_ids"},
                "set_browser_config": {"browser"},
                "set_local_access": {"files", "shell"},
                "finish_setup": {"expected_session"},
            }[action]
            _expect_keys(parameters, {"expected_revision", *edited_keys})
            if slot.runtime is not None:
                raise NativeProtocolError("busy", "Stop the desktop bridge before changing its configuration.")
            with self._host_lock_guard():
                slot.refresh_config()
                if action == "set_allowed_apps":
                    if slot.config is None:
                        raise NativeProtocolError("invalid_request", "Complete desktop setup before saving app access.")
                    config = slot.config.with_allowed_apps(parameters.get("allowed_app_ids"))
                elif action == "set_local_access":
                    config = slot.require_config().with_local_access(parameters.get("files"), parameters.get("shell"))
                elif action == "set_browser_config":
                    config = _updated_browser_config(slot.require_config(), parameters.get("browser"))
                elif action == "finish_setup":
                    config = replace(slot.require_config(), enabled=True)
                else:
                    raw_config = parameters.get("config")
                    config = NativeDesktopConfig.from_payload(raw_config)
                    # Assign IDs to incoming entries only. A v1 update may carry over saved siblings below.
                    config = replace(
                        config,
                        controllers=tuple(replace(entry, pairing_id=new_pairing_id()) for entry in config.controllers),
                    )
                    if isinstance(raw_config, dict) and raw_config.get("v") == 1:
                        controllers, preserve_local_access = merge_single_controller_update(
                            slot.config,
                            config.controllers[0],
                            promote_to_primary=True,
                        )
                        config = replace(config, controllers=controllers)
                    else:
                        preserve_local_access = (
                            slot.config is not None
                            and bool(config.controllers)
                            and all(
                                any(saved.controller == entry.controller for saved in slot.config.controllers)
                                for entry in config.controllers
                            )
                        )
                    # Folder and shell authority carries over only when saving an already-pinned controller identity.
                    previous = slot.config if preserve_local_access else None
                    if previous is not None and "files" not in cast("dict[str, object]", raw_config):
                        config = replace(config, files=previous.files, shell=previous.shell)
                    else:
                        config = config.with_canonical_new_roots(previous.files.roots if previous else ())
                for entry in config.controllers:
                    try:
                        check_controller_binding(slot.runtime_paths.storage_root, entry.controller)
                    except DesktopCommandJournalError as exc:
                        raise NativeProtocolError("invalid_request", str(exc)) from exc
                expected_revision = _required_int(parameters, "expected_revision", minimum=0)
                if action == "finish_setup":
                    from mindroom.desktop.session import desktop_session_path

                    expected_session_raw = parameters.get("expected_session")
                    if not isinstance(expected_session_raw, dict):
                        raise NativeProtocolError("invalid_request", "Expected desktop session must be a JSON object.")
                    expected_session = cast("dict[str, object]", expected_session_raw)
                    _expect_keys(expected_session, {"homeserver", "user_id", "device_id"})
                    for key in expected_session:
                        _required_text(expected_session, key)
                    async with async_exclusive_file_lock(
                        desktop_session_path(slot.runtime_paths).with_suffix(".lock"),
                    ):
                        session_state, session_identity = saved_session_identity(slot.runtime_paths)
                        if session_state != "ready":
                            raise NativeProtocolError(
                                "session_missing",
                                "Sign in to a saved Matrix session before finishing setup.",
                            )
                        if session_identity != expected_session:
                            raise NativeProtocolError(
                                "session_conflict",
                                "The saved Matrix session changed; review setup and retry.",
                            )
                        self._save_slot_config(slot, config, expected_revision)
                else:
                    self._save_slot_config(slot, config, expected_revision)
            slot.last_error = None
            return {}
        if action == "upsert_controller":
            _expect_keys(
                parameters,
                {"expected_revision", "controller", "allowed_requester_ids", "allowed_agent_names"},
            )
            with self._host_lock_guard():
                slot.refresh_config()
                expected_revision = _required_int(parameters, "expected_revision", minimum=0)
                entry = NativeControllerEntry.from_payload(
                    {
                        "controller": parameters.get("controller"),
                        "allowed_requester_ids": parameters.get("allowed_requester_ids"),
                        "allowed_agent_names": parameters.get("allowed_agent_names"),
                    },
                )
                try:
                    check_controller_binding(slot.runtime_paths.storage_root, entry.controller)
                except DesktopCommandJournalError as exc:
                    raise NativeProtocolError("invalid_request", str(exc)) from exc
                current = slot.config
                if current is None:
                    current = NativeDesktopConfig(
                        revision=0,
                        enabled=False,
                        allowed_app_ids=(),
                        capture=NativeCaptureConfig(),
                        browser=NativeBrowserConfig(),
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
                saved = self._save_slot_config(slot, updated, expected_revision)
                if runtime is not None and slot.runtime is runtime:
                    runtime.update_controllers(saved)
            slot.last_error = None
            return {}
        if action == "remove_controller":
            _expect_keys(parameters, {"expected_revision", "controller_key"})
            with self._host_lock_guard():
                slot.refresh_config()
                expected_revision = _required_int(parameters, "expected_revision", minimum=0)
                removed_key = _required_text(parameters, "controller_key")
                updated = slot.require_config().with_removed_controller(removed_key)
                revoke_legacy = slot is self._slots.legacy and not updated.controllers
                if revoke_legacy:
                    updated = updated.without_access()
                slot.config = save_native_config(
                    native_config_path(slot.runtime_paths.storage_root),
                    updated,
                    expected_revision=expected_revision,
                )
                runtime = slot.runtime
                if not slot.config.controllers:
                    try:
                        if revoke_legacy:
                            self._slots.release_legacy_binding()
                    finally:
                        await self._stop_slots([slot])
                        slot.pairing_state = "unpaired"
                elif runtime is not None:
                    runtime.update_controllers(slot.config)
            slot.last_error = None
            return {}
        if action == "pair":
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
        if action == "stop":
            _allow_keys(parameters, {"all"})
            await self._stop_slots([slot], require_active=True)
            return {}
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
            return {}
        if action == "revoke_control":
            revoke_params, controller_key = _optional_controller_key(parameters)
            _expect_keys(revoke_params, set())
            try:
                slot.require_runtime().revoke_control(controller_key=controller_key)
            except ValueError as exc:
                raise NativeProtocolError("control_denied", str(exc)) from exc
            return {}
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
            return {}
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
            return {}
        if action == "revoke_shell":
            revoke_params, controller_key = _optional_controller_key(parameters)
            _expect_keys(revoke_params, set())
            runtime = slot.require_runtime()
            try:
                runtime.revoke_shell(controller_key=controller_key)
            except ValueError as exc:
                raise NativeProtocolError("shell_denied", str(exc)) from exc
            return {}
        if action == "kill_shell_handle":
            _expect_keys(parameters, {"handle"})
            handle = _required_text(parameters, "handle")
            runtime = slot.require_runtime()
            try:
                runtime.kill_shell_handle(handle)
            except ValueError as exc:
                raise NativeProtocolError("shell_denied", str(exc)) from exc
            return {}
        if action == "browser_connect":
            _expect_keys(parameters, set())
            config = slot.require_config()
            if not config.browser.enabled:
                raise NativeProtocolError(
                    "browser_unavailable",
                    "Browser integration is disabled.",
                    recovery="Enable browser integration in Desktop Control.",
                )
            if not browser_runtime_available(config):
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
                await self.start_extension_hub()
            runtime = slot.require_runtime()
            try:
                await runtime.connect_browser()
            except Exception as exc:
                recovery = (
                    "Run `mindroom desktop install-browser-extension`, load the MindRoom Browser Control extension "
                    "in your browser, ensure it is not paused, and retry."
                    if config.browser.mode == "extension"
                    else "Check the configured browser mode and endpoint, then retry."
                )
                raise NativeProtocolError(
                    "browser_unavailable",
                    str(exc) or "Browser connection failed.",
                    recovery=recovery,
                    retryable=True,
                ) from exc
            return {}
        if action == "browser_disconnect":
            _expect_keys(parameters, set())
            await slot.require_runtime().disconnect_browser()
            return {}
        raise NativeProtocolError("invalid_request", "Native desktop action is unsupported.")

    def _save_slot_config(
        self,
        slot: DesktopAccountSlot,
        config: NativeDesktopConfig,
        expected_revision: int,
    ) -> NativeDesktopConfig:
        saved = save_native_config(
            native_config_path(slot.runtime_paths.storage_root),
            config,
            expected_revision=expected_revision,
        )
        slot.config = saved
        # The first controller after revocation pins the currently visible, unbound legacy session again.
        if slot is self._slots.legacy and slot.account_key is not None and saved.controllers:
            self._slots.bind(slot, slot.account_key)
        return saved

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
        scoped = account_key is not None

        with self._host_lock_guard():
            self._slots.discover_legacy_identity()
            # An SSO login without a requested identity must still fit the single-account caller's slot.
            slot = (
                self._slots.resolve(None)
                if expected_key is None
                else self._slots.login_target(expected_key, scoped=scoped, replace_existing=replace_existing)
            )

            def switching_legacy(key: str | None) -> bool:
                return (
                    not scoped
                    and replace_existing
                    and slot is self._slots.legacy
                    and self._slots.legacy_login_needs_revocation(key)
                )

            allow_active = switching_legacy(expected_key)
            _check_login_destination(slot, replace_existing=replace_existing, allow_active=allow_active)
            switch_on_save = False

            def select_paths(homeserver: str, user_id: str) -> RuntimePaths:
                nonlocal slot, switch_on_save
                actual_key = desktop_account_key(homeserver, user_id)
                if expected_key is None:
                    slot = self._slots.login_target(actual_key, scoped=False, replace_existing=replace_existing)
                elif actual_key != expected_key:
                    raise NativeProtocolError("invalid_request", "Matrix login returned a different desktop account.")
                switch_on_save = switching_legacy(actual_key)
                if allow_active and not switch_on_save:
                    # SSO can reveal the same account, which still requires a stopped bridge.
                    _check_login_destination(slot, replace_existing=replace_existing)
                return slot.runtime_paths

            async def before_save() -> None:
                if switch_on_save:
                    await self._stop_slots([slot])
                    self._slots.revoke_legacy_for_switch()

            try:
                if self._dependencies.login is not None:
                    details = await self._dependencies.login(slot.runtime_paths, parameters)
                    select_paths(_required_text(details, "homeserver"), _required_text(details, "user_id"))
                    await before_save()
                else:
                    details = await _login(
                        self._runtime_paths,
                        parameters,
                        select_paths=select_paths,
                        before_save=before_save,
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
            actual_key = desktop_account_key(_required_text(details, "homeserver"), _required_text(details, "user_id"))
            self._slots.bind(slot, actual_key, allow_unpinned_switch=replace_existing and not scoped)
            slot.pairing_state = "unpaired"
        return {**_redacted_identity(details), "account_key": actual_key, "status": self.status()}

    async def _start_account(self, parameters: dict[str, object]) -> dict[str, object]:
        account_key, parameters = _split_account_key(parameters)
        _expect_keys(parameters, set())
        epoch = self._stop_all_epoch
        # Reserve the slot against setup edits, then release the lock before Matrix or browser startup.
        async with self._setup_lock:
            self._require_available()
            if epoch != self._stop_all_epoch:
                raise NativeProtocolError("not_running", "Desktop bridge startup was stopped.")
            self._slots.discover_legacy_identity()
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
        self._ensure_host_lock()
        self._helper_stopped = False
        slot.state = "starting"

        async def start() -> None:
            try:
                if config.browser.enabled and config.browser.mode == "extension":
                    await self.start_extension_hub()
                slot.require_matching_session()
                runtime = (
                    self._dependencies.runtime_factory(slot.runtime_paths, config)
                    if self._dependencies.runtime_factory is not None
                    else NativeBridgeRuntime(
                        slot.runtime_paths,
                        config,
                        extension_hub=self._extension_hub,
                        approval_interlock=self._approval_interlock,
                    )
                )
                await runtime.start()
                slot.runtime = runtime
                if slot.stop_task is not None:
                    _fence_runtime(runtime)
            except NativeProtocolError:
                if slot.stop_task is None:
                    slot.state = "faulted"
                raise
            except Exception as exc:
                from mindroom.desktop.startup_errors import desktop_startup_error

                if slot.stop_task is None:
                    slot.state = "faulted"
                raise desktop_startup_error(exc) from exc
            else:
                if slot.stop_task is None:
                    slot.state = "running"

        slot.startup_task = asyncio.create_task(start(), name="native_desktop_start")
        # Also runs if Stop All cancels the task before its coroutine first executes.
        slot.startup_task.add_done_callback(lambda task: self._slot_start_finished(slot, task))
        return slot.startup_task

    def _slot_start_finished(self, slot: DesktopAccountSlot, task: asyncio.Task[None]) -> None:
        if slot.startup_task is task:
            slot.startup_task = None
            if task.cancelled() and slot.stop_task is None:
                slot.state = "running"
            self._release_host_lock_if_idle()

    def _begin_slot_stop(self, slot: DesktopAccountSlot) -> asyncio.Task[None] | None:
        if slot.stop_task is not None or not slot.active:
            return slot.stop_task
        slot.state = "stopping"
        startup = slot.startup_task
        if startup is not None and not startup.cancelling():
            startup.cancel()
        if slot.runtime is not None:
            _fence_runtime(slot.runtime)

        async def drain() -> None:
            try:
                if startup is not None:
                    await asyncio.gather(startup, return_exceptions=True)
                if slot.runtime is not None:
                    await slot.runtime.stop()
            finally:
                slot.runtime = None
                slot.stop_task = None
                slot.state = "running"
                self._release_host_lock_if_idle()

        slot.stop_task = asyncio.create_task(drain(), name="native_desktop_stop")
        return slot.stop_task

    async def _stop_all(self, account_key: str | None) -> None:
        if account_key is not None:
            raise NativeProtocolError("invalid_request", "Stop all cannot be combined with account_key.")
        # Admission and the whole fence are atomic on the event loop: neither yields before registering/cancelling tasks.
        self._stop_all_epoch += 1
        await self._stop_slots(self._slots.configured())

    async def _stop_slots(self, slots: list[DesktopAccountSlot], *, require_active: bool = False) -> None:
        # Fence every account before yielding the event loop to any of their drain tasks.
        tasks = [task for slot in slots if (task := self._begin_slot_stop(slot)) is not None]
        if require_active and not tasks:
            raise NativeProtocolError("not_running", "The desktop bridge is not running.")
        for result in await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True)):
            if isinstance(result, BaseException):
                raise result

    async def shutdown(self) -> None:
        """Fence all slots immediately, then drain before closing the device hub."""
        self._shutting_down = True
        try:
            await self._stop_all(None)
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
        if self._config_mutations or any(slot.active for slot in self._slots.configured()):
            return
        if self._shutting_down:
            return  # Shutdown retains ownership through the final hub close.
        lock_fd, self._host_lock_fd = self._host_lock_fd, None
        _release_host_lock(lock_fd)


def _split_account_key(parameters: dict[str, object]) -> tuple[str | None, dict[str, object]]:
    if "account_key" not in parameters:
        return None, parameters
    params = parameters.copy()
    account_key = params.pop("account_key")
    if not is_desktop_account_key(account_key):
        raise NativeProtocolError("invalid_request", "account_key must contain exactly 64 lowercase hex characters.")
    return account_key, params


def _fence_runtime(runtime: NativeBridgeRuntimeProtocol) -> None:
    # Injected runtimes may have no authority to fence; every real NativeBridgeRuntime does.
    if callable(fence := getattr(runtime, "fence", None)):
        fence()


class NativeBridgeRuntime:
    """Run one Desktop bridge session for the app, recording a worker failure for its status."""

    def __init__(
        self,
        runtime_paths: RuntimePaths,
        config: NativeDesktopConfig,
        deps: DesktopBridgeSessionDeps | None = None,
        *,
        extension_hub: BrowserExtensionHub | None = None,
        approval_interlock: DesktopApprovalInterlock | None = None,
    ) -> None:
        self._runtime_paths, self._config = runtime_paths, config
        self._deps = deps
        self._extension_hub = extension_hub
        self._approval_interlock = approval_interlock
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
            approval_interlock=self._approval_interlock,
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
        """Verify one pinned controller device on this running Matrix client."""
        await self._required_session().verify_controller(entry.controller)

    def update_controllers(self, config: NativeDesktopConfig) -> dict[str, object]:
        """Hot-reload live bridge controllers from saved config without restarting the session."""
        session = self._required_session()
        self._config = config
        return session.update_controllers(config)

    async def pair_controller(self, controller: PinnedMatrixDevice, *, code: str) -> dict[str, str]:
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

    async def connect_browser(self) -> None:
        """Connect the configured installed-profile extension."""
        await self._required_browser().execute("start", {})

    async def disconnect_browser(self) -> None:
        """Disconnect the installed-profile extension without stopping Matrix."""
        await self._required_browser().execute("stop", {})

    def _live_session(self) -> DesktopBridgeSession | None:
        return self._session if self._session is not None and self._session.live else None

    def _required_session(self) -> DesktopBridgeSession:
        session = self._live_session()
        if session is None:
            raise ValueError("The desktop bridge is not running.")
        return session

    def _required_bridge(self) -> DesktopBridge:
        return self._required_session().bridge

    def _required_browser(self) -> BrowserProvider:
        session = self._live_session()
        if session is None or session.browser is None:
            raise ValueError("Browser integration is not configured.")
        return session.browser

    async def _supervise(self, session: DesktopBridgeSession) -> None:
        from mindroom.desktop.bridge_session import first_worker_exit

        self._fault = str(await first_worker_exit(session.workers))
        await session.close()


def _check_login_destination(slot: DesktopAccountSlot, *, replace_existing: bool, allow_active: bool = False) -> None:
    from mindroom.desktop.session import desktop_session_path

    if slot.active and not allow_active:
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
    before_save: Callable[[], Awaitable[None]],
    cloudflare_access: bool,
) -> dict[str, object]:
    from mindroom.desktop.session import (
        client_ed25519_fingerprint,
        desktop_session_path,
        login_desktop_client,
        resolve_desktop_login_method,
        save_desktop_session,
    )
    from mindroom.desktop.sso import receive_sso_login_token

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
            login_token = await asyncio.to_thread(
                receive_sso_login_token,
                homeserver,
                open_browser=True,
                announce=lambda message: print(message, file=sys.stderr, flush=True),
                idp_id=_optional_text(parameters, "sso_idp"),
            )
    destination = runtime_paths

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
        await before_save()
        save_desktop_session(desktop_session_path(destination), session)
        return {
            "homeserver": session.homeserver,
            "user_id": session.user_id,
            "device_id": session.device_id,
            "ed25519": client_ed25519_fingerprint(owner.client),
        }
    finally:
        await owner.close()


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


async def serve_native_stream(
    host: NativeDesktopHost,
    *,
    input_stream: BinaryIO,
    output_stream: BinaryIO,
) -> None:
    """Serve bounded NDJSON until the parent closes stdin."""
    sequence = 0
    emit_lock = asyncio.Lock()
    last_status = ""

    async def emit(payload: dict[str, object]) -> None:
        async with emit_lock:
            output_stream.write(encode_native_message(payload))
            output_stream.flush()

    async def emit_status_if_changed() -> None:
        nonlocal last_status, sequence
        status = host.status()
        rendered = repr(status)
        if rendered == last_status:
            return
        last_status = rendered
        sequence += 1
        await emit({"v": NATIVE_PROTOCOL_VERSION, "type": "status", "sequence": sequence, "status": status})

    status_changed = asyncio.Event()
    unsubscribe_status = host.add_status_change_listener(status_changed.set)

    async def watch_status() -> None:
        while True:
            with suppress(TimeoutError):
                await asyncio.wait_for(status_changed.wait(), timeout=1.0)
            status_changed.clear()
            await emit_status_if_changed()

    await host.start_extension_hub()
    await emit(host.hello())
    await emit_status_if_changed()
    watcher = asyncio.create_task(watch_status(), name="native_desktop_status")
    regular_tasks: set[asyncio.Task[None]] = set()
    stop_tasks: set[asyncio.Task[None]] = set()
    stop_all_tasks: set[asyncio.Task[None]] = set()

    async def respond_error(request_id: str | None, error: NativeProtocolError) -> None:
        await emit(
            {
                "v": NATIVE_PROTOCOL_VERSION,
                "type": "response",
                "request_id": request_id,
                "ok": False,
                "error": error.to_payload(),
            },
        )

    async def answer(request: NativeRequest) -> None:
        try:
            result = await host.handle(request)
            await emit(
                {
                    "v": NATIVE_PROTOCOL_VERSION,
                    "type": "response",
                    "request_id": request.request_id,
                    "ok": True,
                    "result": result,
                },
            )
            if request.action != "status":
                await emit_status_if_changed()
        except NativeProtocolError as exc:
            await respond_error(request.request_id, exc)

    try:
        while line := await _read_native_line(input_stream):
            try:
                request = parse_native_request(line.rstrip(b"\r\n"))
            except NativeProtocolError as exc:
                await respond_error(None, exc)
                continue
            if request.action in _IMMEDIATE_NATIVE_ACTIONS:
                await answer(request)
                continue
            if request.action == "stop":
                tasks = stop_all_tasks if request.parameters.get("all") is True else stop_tasks
                limit = _MAX_STOP_NATIVE_REQUESTS
            else:
                tasks, limit = regular_tasks, _MAX_REGULAR_NATIVE_REQUESTS
            if len(tasks) >= limit:
                await respond_error(
                    request.request_id,
                    NativeProtocolError(
                        "busy",
                        "The native desktop helper is handling its maximum number of local requests.",
                        recovery="Wait for the current operation to finish, then retry.",
                        retryable=True,
                    ),
                )
                continue
            task = asyncio.create_task(answer(request), name=f"native_desktop_request_{request.action}")
            tasks.add(task)
            task.add_done_callback(tasks.discard)
            await asyncio.sleep(0)
    finally:
        for task in regular_tasks:
            task.cancel()
        shutdown = asyncio.create_task(host.shutdown(), name="native_desktop_shutdown")
        try:
            await asyncio.gather(*regular_tasks, *stop_tasks, *stop_all_tasks, return_exceptions=True)
        finally:
            unsubscribe_status()
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            await shutdown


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
    await serve_native_stream(
        NativeDesktopHost(runtime_paths, helper_version=helper_version),
        input_stream=sys.stdin.buffer,
        output_stream=protocol_output,
    )


def _resolve_pair_controller(config: NativeDesktopConfig, controller_key: str | None) -> NativeControllerEntry:
    if controller_key is None:
        if not config.controllers:
            raise NativeProtocolError(
                "configuration_missing",
                "Native desktop configuration has no paired controllers.",
            )
        return config.controllers[0]
    for entry in config.controllers:
        if controller_journal_key(entry.controller) == controller_key:
            return entry
    raise NativeProtocolError("invalid_request", "Unknown desktop controller.")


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


def _optional_controller_key(parameters: dict[str, object]) -> tuple[dict[str, object], str | None]:
    if "controller_key" not in parameters:
        return parameters, None
    controller_key = _required_text(parameters, "controller_key")
    return {key: value for key, value in parameters.items() if key != "controller_key"}, controller_key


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


_SET_BROWSER_CONFIG_ALLOWED_KEYS = frozenset(
    {
        "enabled",
        "executable_path",
        "user_data_dir",
        "mode",
        "cdp_url",
        "profile_dir",
        "allow_private_networks",
        "allow_loopback",
    },
)


def _updated_browser_config(current: NativeDesktopConfig, browser_raw: object) -> NativeDesktopConfig:
    if not isinstance(browser_raw, dict):
        raise NativeProtocolError("invalid_request", "Native desktop browser must be a JSON object.")
    browser = cast("dict[str, object]", browser_raw)
    if "enabled" not in browser or not set(browser) <= _SET_BROWSER_CONFIG_ALLOWED_KEYS:
        raise NativeProtocolError("invalid_request", "Native desktop browser has unsupported fields.")
    same_mode = "mode" not in browser or browser["mode"] == current.browser.mode
    merged_browser: dict[str, object] = {
        "enabled": browser["enabled"],
        "executable_path": (
            browser["executable_path"]
            if "executable_path" in browser
            else (str(current.browser.executable_path) if current.browser.executable_path else None)
        ),
        "user_data_dir": (
            browser["user_data_dir"]
            if "user_data_dir" in browser
            else (str(current.browser.user_data_dir) if current.browser.user_data_dir else None)
        ),
        "timeout_seconds": current.browser.timeout_seconds,
        "mode": browser.get("mode", current.browser.mode),
        "cdp_url": browser.get("cdp_url", current.browser.cdp_url if same_mode else None),
        "profile_dir": browser.get(
            "profile_dir",
            str(current.browser.profile_dir) if same_mode and current.browser.profile_dir else None,
        ),
        "allow_private_networks": browser.get("allow_private_networks", current.browser.allow_private_networks),
        "allow_loopback": browser.get("allow_loopback", current.browser.allow_loopback),
    }
    payload = current.to_payload()
    payload["browser"] = merged_browser
    config = NativeDesktopConfig.from_payload(payload, validate_browser_paths=False)
    if (
        config.browser.executable_path != current.browser.executable_path
        and config.browser.executable_path is not None
        and not config.browser.executable_path.is_file()
    ):
        raise NativeProtocolError("invalid_request", "Native desktop browser executable_path must be a file.")
    if (
        config.browser.user_data_dir != current.browser.user_data_dir
        and config.browser.user_data_dir is not None
        and not config.browser.user_data_dir.is_dir()
    ):
        raise NativeProtocolError("invalid_request", "Native desktop browser user_data_dir must be a directory.")
    if (
        config.browser.profile_dir != current.browser.profile_dir
        and config.browser.profile_dir is not None
        and config.browser.profile_dir.exists()
        and not config.browser.profile_dir.is_dir()
    ):
        raise NativeProtocolError("invalid_request", "Native desktop browser profile_dir must be a directory.")
    return config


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
    "NativeBridgeRuntime",
    "NativeDesktopHost",
    "NativeHostDependencies",
    "desktop_host_lock",
    "run_native_stdio",
    "serve_native_stream",
]
