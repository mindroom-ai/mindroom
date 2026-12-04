"""Native desktop account storage, runtime state and status projection."""

# ruff: noqa: D102, EM101, PLC0415 - the protocol mirrors the documented runtime methods

from __future__ import annotations

import json
import stat
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol, cast

from mindroom.desktop.account_key import desktop_account_key, is_desktop_account_key
from mindroom.desktop.command_journal import controller_journal_key
from mindroom.desktop.native_config import (
    NativeConfigError,
    NativeControllerEntry,
    NativeDesktopConfig,
    load_native_config,
    native_config_path,
    save_native_config,
)
from mindroom.desktop.native_protocol import NativeProtocolError
from mindroom.durable_write import fsync_directory_durable, write_json_file_durable
from mindroom.file_locks import advisory_file_lock

if TYPE_CHECKING:
    import asyncio
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.matrix.device_identity import PinnedMatrixDevice


class NativeBridgeRuntimeProtocol(Protocol):
    """Bridge operations exposed to the local coordinator."""

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    def status(self) -> dict[str, object]: ...
    def grant_control(
        self,
        duration_seconds: int | None = None,
        *,
        computer: bool = False,
        controller_key: str | None = None,
    ) -> dict[str, object]: ...
    def revoke_control(self, *, controller_key: str | None = None) -> dict[str, object]: ...
    def decide_shell(
        self,
        approval_id: str,
        *,
        approved: bool,
        auto_approve_seconds: int,
        auto_approve_until_revoked: bool = False,
    ) -> dict[str, object]: ...
    def grant_shell(
        self,
        duration_seconds: int | None = None,
        *,
        until_revoked: bool = False,
        controller_key: str | None = None,
    ) -> dict[str, object]: ...
    def revoke_shell(self, *, controller_key: str | None = None) -> dict[str, object]: ...
    def kill_shell_handle(self, handle: str) -> dict[str, object]: ...
    async def verify_controller(self, entry: NativeControllerEntry) -> None: ...
    def update_controllers(self, config: NativeDesktopConfig) -> dict[str, object]: ...
    async def pair_controller(self, controller: PinnedMatrixDevice, *, code: str) -> dict[str, str]: ...
    async def connect_browser(self) -> None: ...
    async def disconnect_browser(self) -> None: ...


@dataclass(slots=True)
class DesktopAccountSlot:
    """One native bridge configuration and its isolated lifecycle."""

    runtime_paths: RuntimePaths
    account_key: str | None = None
    runtime: NativeBridgeRuntimeProtocol | None = None
    startup_task: asyncio.Task[None] | None = None
    stop_task: asyncio.Task[None] | None = None
    state: str = "running"
    last_error: dict[str, object] | None = None
    pairing_state: str = "unpaired"
    config: NativeDesktopConfig | None = None
    config_error: dict[str, object] | None = None
    config_error_revision: int = 0
    _binding_error: NativeProtocolError | None = None

    @property
    def active(self) -> bool:
        """Whether this slot requires the host lock (including startup and drain)."""
        return self.runtime is not None or self.startup_task is not None or self.stop_task is not None

    @property
    def _has_saved_data(self) -> bool:
        """Whether this storage root has a config or session, including invalid files needing repair."""
        from mindroom.desktop.session import desktop_session_path

        session_path = desktop_session_path(self.runtime_paths)
        config_path = native_config_path(self.runtime_paths.storage_root)
        return any(path.exists() or path.is_symlink() for path in (session_path, config_path))

    def _identity_error(self, state: str, identity: dict[str, str]) -> NativeProtocolError | None:
        if self._binding_error is not None:
            return self._binding_error
        if self.account_key is None or state != "ready":
            return None
        try:
            if desktop_account_key(identity["homeserver"], identity["user_id"]) == self.account_key:
                return None
        except ValueError:
            pass
        return NativeProtocolError("session_conflict", "The saved Matrix session belongs to another account.")

    def require_matching_session(self) -> None:
        """Do not serve a different Matrix identity under a keyed config after external edits."""
        if (error := self._identity_error(*saved_session_identity(self.runtime_paths))) is not None:
            raise error

    def refresh_config(self) -> None:
        """Follow terminal edits while stopped without changing a running bridge's authority."""
        if self.runtime is not None or self.startup_task is not None:
            return
        try:
            config = load_native_config(native_config_path(self.runtime_paths.storage_root))
        except NativeConfigError as exc:
            self.config = None
            self.config_error_revision = exc.revision
            self.config_error = (
                NativeProtocolError(exc.code, str(exc)).to_payload() if exc.code != "configuration_missing" else None
            )
        else:
            if self.config is not None and _primary_controller(self.config) != _primary_controller(config):
                self.pairing_state = "unpaired"
            self.config = config
            self.config_error = None
            self.config_error_revision = 0

    def status(self, extension_summary: dict[str, object]) -> dict[str, object]:
        """Return one account's redacted status."""
        self.refresh_config()
        config = self.config
        session_state, session_identity = saved_session_identity(self.runtime_paths)
        runtime_status = self.runtime.status() if self.runtime is not None else {}
        identity_error = None
        if isinstance(opened := runtime_status.get("session"), dict):
            # A running bridge keeps the session it opened, whatever a later login saved.
            session_state, session_identity = "ready", cast("dict[str, str]", opened)
        elif (identity_error := self._identity_error(session_state, session_identity)) is not None:
            session_state, session_identity = "invalid", {}
        gui_mode = str(runtime_status.get("gui_mode", "stopped"))
        bridge_state = (
            gui_mode if gui_mode in {"stopped", "observe_only", "control", "stopping", "faulted"} else "faulted"
        )
        if self.state == "stopping":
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
        return {
            "config": {
                "state": "ready" if config is not None else ("invalid" if self.config_error else "missing"),
                "revision": config.revision if config is not None else self.config_error_revision,
                "enabled": config.enabled if config is not None else False,
                "controller_user_id": primary.user_id if primary is not None else None,
                "controller_device_id": primary.device_id if primary is not None else None,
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
                "state": self.pairing_state,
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
                    identity_error.to_payload() if identity_error else self.config_error or self.last_error,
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
                extension_summary=extension_summary,
            ),
            "apps": [
                {"id": app_id, "name": app_id, "installed": None, "running": None}
                for app_id in (config.allowed_app_ids if config is not None else ())
            ],
        }

    def require_config(self) -> NativeDesktopConfig:
        """Return the saved config or the setup error expected on the wire."""
        if self.config is None:
            raise NativeProtocolError(
                "configuration_missing",
                "Native desktop configuration is missing.",
                recovery="Complete Desktop Control setup first.",
            )
        return self.config

    def require_runtime(self) -> NativeBridgeRuntimeProtocol:
        """Allow new operations only on a started runtime not being drained."""
        if self.runtime is None or self.stop_task is not None:
            raise NativeProtocolError("not_running", "The desktop bridge is not running.")
        return self.runtime


class DesktopAccountSlots:
    """Find account roots without moving a legacy session, keys, or journal."""

    def __init__(self, runtime_paths: RuntimePaths, *, persist_legacy: bool = True) -> None:
        self.legacy = DesktopAccountSlot(runtime_paths)
        bridge_dir = runtime_paths.storage_root / "desktop_bridge"
        self._accounts_dir = bridge_dir / "accounts"
        self._legacy_binding = bridge_dir / "legacy_account_key.json"
        self.accounts: dict[str, DesktopAccountSlot] = {}
        if self._accounts_dir.is_dir() and not self._accounts_dir.is_symlink():
            for path in sorted(self._accounts_dir.iterdir()):
                if is_desktop_account_key(path.name) and path.is_dir() and not path.is_symlink():
                    slot = self._new_slot(path.name)
                    if slot._has_saved_data:
                        self.accounts[path.name] = slot
        self.discover_legacy_identity(persist=persist_legacy)

    def discover_legacy_identity(self, *, persist: bool = True) -> None:
        """Refresh inferred identities without relabeling a running or pinned legacy account."""
        slot = self.legacy
        if slot.active:
            return
        try:
            key = _load_legacy_binding(self._legacy_binding)
            if key is not None:
                slot.refresh_config()
                if slot.config_error is None and not (slot.config and slot.config.controllers):
                    key = self._discard_stale_legacy_binding()
                if key is not None:
                    self.bind(slot, key, persist=False, allow_unpinned_switch=True)
                    return
            state, identity = saved_session_identity(slot.runtime_paths) if slot._has_saved_data else ("missing", {})
            if state == "ready":
                key = desktop_account_key(identity["homeserver"], identity["user_id"])
                self.bind(slot, key, persist=persist, allow_unpinned_switch=True)
            else:
                slot.refresh_config()
                if not (slot.config and slot.config.controllers):
                    self._clear_legacy_identity()
        except (OSError, ValueError) as exc:
            # A suspect legacy root must not get in the way of independently configured slots.
            slot._binding_error = NativeProtocolError("session_conflict", str(exc))

    def _new_slot(self, account_key: str) -> DesktopAccountSlot:
        """Return a candidate slot without exposing it until a mutation succeeds."""
        path = self._accounts_dir / account_key
        if self._accounts_dir.is_symlink() or path.is_symlink():
            raise NativeProtocolError("invalid_request", "Desktop account storage must not be a symbolic link.")
        return DesktopAccountSlot(replace(self.legacy.runtime_paths, storage_root=path), account_key)

    def bind(
        self,
        slot: DesktopAccountSlot,
        account_key: str,
        *,
        persist: bool = True,
        allow_unpinned_switch: bool = False,
    ) -> None:
        """Publish an account, optionally pinning its legacy root to this identity on disk."""
        if slot is self.legacy:
            slot.refresh_config()
            if persist and slot.config is not None and slot.config.controllers:
                with advisory_file_lock(self._legacy_binding.with_suffix(".lock")):
                    if self._check_legacy_binding(account_key, allow_unpinned_switch=allow_unpinned_switch) is None:
                        write_json_file_durable(self._legacy_binding, account_key, strict_atomic_replace=True)
            else:
                self._check_legacy_binding(account_key, allow_unpinned_switch=allow_unpinned_switch)
            slot._binding_error = None
            if slot.account_key is not None and slot.account_key != account_key:
                del self.accounts[slot.account_key]
        slot.account_key = account_key
        self.accounts[account_key] = slot

    def _check_legacy_binding(self, account_key: str, *, allow_unpinned_switch: bool) -> str | None:
        bound_key = _load_legacy_binding(self._legacy_binding)
        if account_key in self.accounts and self.accounts[account_key] is not self.legacy:
            raise NativeProtocolError("session_conflict", "The legacy session matches a separate desktop account.")
        slot = self.legacy
        different_session = slot.account_key not in (None, account_key)
        if (
            allow_unpinned_switch
            and bound_key in (None, account_key)
            and (different_session or (slot.account_key is None and slot._binding_error is not None))
        ):
            # A stopped, controller-free legacy slot may follow a replacement session or binding.
            slot.refresh_config()
            if not slot.active and slot.config_error is None and not (slot.config and slot.config.controllers):
                return bound_key
            different_session = True
        if bound_key not in (None, account_key) or different_session:
            raise NativeProtocolError(
                "session_conflict",
                "The legacy storage is bound to another account.",
                recovery="Revoke existing desktop access before switching accounts, or use an account-aware client.",
            )
        return bound_key

    def _discard_stale_legacy_binding(self) -> str | None:
        slot = self.legacy
        with advisory_file_lock(self._legacy_binding.with_suffix(".lock")):
            key = _load_legacy_binding(self._legacy_binding)
            slot.refresh_config()
            if slot.config_error is not None or (slot.config and slot.config.controllers):
                return key
            self._unlink_legacy_binding()
        self._clear_legacy_identity()
        return None

    def _unlink_legacy_binding(self) -> None:
        if self._legacy_binding.exists() or self._legacy_binding.is_symlink():
            self._legacy_binding.unlink()
            fsync_directory_durable(self._legacy_binding.parent)

    def release_legacy_binding(self) -> None:
        """Unpin legacy storage immediately, keeping an active runtime's identity through drain."""
        with advisory_file_lock(self._legacy_binding.with_suffix(".lock")):
            self._unlink_legacy_binding()
        if not self.legacy.active:
            self._clear_legacy_identity()

    def _clear_legacy_identity(self) -> None:
        key = self.legacy.account_key
        if key is not None:
            del self.accounts[key]
        self.legacy.account_key = None
        self.legacy._binding_error = None

    def has_unclaimed_legacy(self) -> bool:
        """Whether a configured legacy root has no known account key."""
        slot = self.legacy
        return slot.account_key is None and (slot.active or slot._has_saved_data)

    def configured(self) -> list[DesktopAccountSlot]:
        """Return configured slots in deterministic primary-first order."""
        named = [self.accounts[key] for key in sorted(self.accounts) if self.accounts[key] is not self.legacy]
        if self.legacy.account_key is not None or self.has_unclaimed_legacy():
            return [self.legacy, *named]
        return named

    def primary(self) -> DesktopAccountSlot:
        """Return the slot projected at top level for pre-multi-account callers."""
        return next(iter(self.configured()), self.legacy)

    def resolve(self, account_key: str | None, *, create: bool = False) -> DesktopAccountSlot:
        """Select an explicit account or the single-account fallback."""
        if account_key is not None:
            slot = self.accounts.get(account_key)
            if slot is not None:
                return slot
            if create:
                return self._new_slot(account_key)
            raise NativeProtocolError("account_not_found", "No desktop account has that account_key.")
        configured = self.configured()
        if len(configured) > 1:
            raise NativeProtocolError(
                "account_key_required",
                "Specify account_key when multiple desktop accounts are configured.",
            )
        return next(iter(configured), self.legacy)

    def resolve_legacy_for_revocation(self, account_key: str | None) -> DesktopAccountSlot:
        """Route controller removal to legacy storage even if it has no account key."""
        if account_key is not None:
            raise NativeProtocolError("invalid_request", "Specify either account_key or legacy, not both.")
        if self.legacy.account_key is not None:
            raise NativeProtocolError(
                "account_key_required",
                "Specify account_key when the legacy desktop account has a known identity.",
            )
        return self.legacy

    def login_target(self, account_key: str, *, scoped: bool, replace_existing: bool) -> DesktopAccountSlot:
        """Select a slot without creating a second account for clients that cannot route to it."""
        if not scoped:
            slot = self.resolve(None)
            if slot is self.legacy:
                return self.legacy_login_target(account_key, replace_existing=replace_existing)
            if slot.account_key != account_key:
                raise NativeProtocolError(
                    "session_conflict",
                    "This client cannot switch to a different desktop account. Use an account-aware client.",
                )
            return slot
        if (existing := self.accounts.get(account_key)) is not None:
            return existing
        self.legacy.refresh_config()
        if (
            self.legacy.account_key is None
            and self.legacy._binding_error is None
            and self.legacy.config_error is None
            and not self.legacy_login_needs_revocation(account_key)
            and (
                not self.accounts
                or (self.legacy._has_saved_data and saved_session_identity(self.legacy.runtime_paths)[0] == "missing")
            )
        ):
            return self.legacy
        return self._new_slot(account_key)

    def legacy_login_target(self, account_key: str, *, replace_existing: bool) -> DesktopAccountSlot:
        """Validate an explicit legacy target, allowing same-account rotation with named siblings."""
        slot = self.legacy
        if (existing := self.accounts.get(account_key)) is not None and existing is not slot:
            raise NativeProtocolError("session_conflict", "The legacy session matches a separate desktop account.")
        if slot.account_key != account_key and any(sibling is not slot for sibling in self.accounts.values()):
            raise NativeProtocolError(
                "account_key_required",
                "Cannot switch the legacy login with multiple desktop accounts.",
            )
        slot.refresh_config()
        if slot.config_error is not None:
            raise NativeProtocolError("session_conflict", "Repair the legacy desktop configuration before signing in.")
        if self.legacy_login_needs_revocation(account_key) and not replace_existing:
            raise NativeProtocolError(
                "session_conflict",
                "The saved legacy access cannot be carried over to this account.",
                recovery="Explicitly replace the saved login to revoke that access.",
            )
        # Check the old pin if switching a known identity, before revoking it or the saved config.
        self._check_legacy_binding(slot.account_key or account_key, allow_unpinned_switch=False)
        return slot

    def legacy_login_needs_revocation(self, account_key: str | None) -> bool:
        """A different or unverified owner must not pass legacy access to a new login."""
        slot = self.legacy
        if slot.account_key is not None:
            return slot.account_key != account_key
        return bool(slot.config and slot.config.controllers)

    def revoke_legacy_for_switch(self) -> None:
        """Durably revoke prior authority before saving a different legacy login under the host lock."""
        slot = self.legacy
        slot.refresh_config()
        if slot.config_error is not None:
            raise NativeProtocolError(
                "session_conflict",
                "Repair the legacy desktop configuration before switching accounts.",
            )
        if (config := slot.config) is not None and (revoked := config.without_access()) != config:
            slot.config = save_native_config(
                native_config_path(slot.runtime_paths.storage_root),
                revoked,
                expected_revision=config.revision,
            )
        self.release_legacy_binding()
        slot.pairing_state = "unpaired"


def bind_legacy_account(
    runtime_paths: RuntimePaths,
    homeserver: str,
    user_id: str,
) -> None:
    """Validate and pin CLI run to the exact saved legacy identity."""
    slots = DesktopAccountSlots(runtime_paths, persist_legacy=False)
    slots.bind(slots.legacy, desktop_account_key(homeserver, user_id))


def _load_legacy_binding(path: Path) -> str | None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if stat.S_ISREG(mode):
        try:
            if is_desktop_account_key(key := json.loads(path.read_text(encoding="utf-8"))):
                return key
        except ValueError:
            pass
    raise NativeProtocolError("session_conflict", "The legacy desktop account binding is invalid.")


def _primary_controller(config: NativeDesktopConfig | None) -> PinnedMatrixDevice | None:
    return config.controllers[0].controller if config is not None and config.controllers else None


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


def browser_runtime_available(config: NativeDesktopConfig | None) -> bool:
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
    extension_summary: dict[str, object],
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
        "user_data_dir": str(config.browser.user_data_dir) if config and config.browser.user_data_dir else None,
        "runtime": "available" if browser_runtime_available(config) else "missing",
        "extension": extension_state,
        "extension_peer": extension_summary,
        "reconnect_token_configured": False,
        "last_error": None,
    }


def saved_session_identity(runtime_paths: RuntimePaths) -> tuple[str, dict[str, str]]:
    """Read only the saved device identity, without opening a Matrix connection."""
    # Keep the Matrix/crypto imports in session out of native protocol startup.
    from mindroom.desktop.session import (
        DesktopSessionError,
        DesktopSessionNotFoundError,
        desktop_session_path,
        load_desktop_session,
    )

    try:
        session = load_desktop_session(desktop_session_path(runtime_paths))
    except DesktopSessionNotFoundError:
        return "missing", {}
    except (DesktopSessionError, OSError):
        return "invalid", {}
    return "ready", {
        "homeserver": session.homeserver,
        "user_id": session.user_id,
        "device_id": session.device_id,
    }
