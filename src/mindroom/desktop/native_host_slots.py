"""Native desktop account storage and runtime state."""

# ruff: noqa: D102, EM101, PLC0415 - the protocol mirrors the documented runtime methods

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from mindroom.desktop.account_key import desktop_account_key, is_desktop_account_key
from mindroom.desktop.native_config import (
    NativeConfigError,
    NativeControllerEntry,
    NativeDesktopConfig,
    load_native_config,
    native_config_path,
)
from mindroom.desktop.native_protocol import NativeProtocolError

if TYPE_CHECKING:
    import asyncio

    from mindroom.constants import RuntimePaths
    from mindroom.matrix.device_identity import PinnedMatrixDevice

__all__ = [
    "DesktopAccountSlot",
    "DesktopAccountSlots",
    "NativeBridgeRuntimeProtocol",
    "saved_session_identity",
    "session_conflict",
]


class NativeBridgeRuntimeProtocol(Protocol):
    """Bridge operations exposed to the local coordinator."""

    async def start(self) -> None: ...
    def fence(self) -> None: ...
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
    def require_controller_upsert_allowed(self) -> None: ...
    def retire_controller(self, controller_key: str) -> None: ...
    def update_controllers(self, config: NativeDesktopConfig) -> dict[str, object] | None: ...
    async def pair_controller(self, controller: PinnedMatrixDevice, *, code: str) -> dict[str, str]: ...
    async def connect_browser(self) -> None: ...
    async def disconnect_browser(self) -> None: ...


@dataclass(slots=True)
class DesktopAccountSlot:
    """One native bridge configuration and its isolated lifecycle."""

    runtime_paths: RuntimePaths
    account_key: str
    runtime: NativeBridgeRuntimeProtocol | None = None
    startup_task: asyncio.Task[None] | None = None
    stop_task: asyncio.Task[None] | None = None
    last_error: dict[str, object] | None = None
    pairing_state: str = "unpaired"
    config: NativeDesktopConfig | None = None
    config_error: dict[str, object] | None = None
    config_error_revision: int = 0

    @property
    def active(self) -> bool:
        """Whether this slot requires the host lock (including startup and drain)."""
        return self.runtime is not None or self.startup_task is not None or self.stop_task is not None

    def session_matches(self, identity: dict[str, str]) -> bool:
        """Check that a loaded session belongs to this storage key."""
        try:
            return desktop_account_key(identity["homeserver"], identity["user_id"]) == self.account_key
        except ValueError:
            return False

    def require_matching_session(self) -> None:
        """Do not serve a different Matrix identity in this slot after external edits."""
        state, identity = saved_session_identity(self.runtime_paths)
        if state == "ready" and not self.session_matches(identity):
            raise session_conflict()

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
            if self.config is not None and self.config.controllers != config.controllers:
                self.pairing_state = "unpaired"
            self.config = config
            self.config_error = None
            self.config_error_revision = 0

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
    """Open only keyed account roots under the device storage root."""

    def __init__(self, runtime_paths: RuntimePaths) -> None:
        self._runtime_paths = runtime_paths
        self._accounts_dir = runtime_paths.storage_root / "accounts"
        self.accounts: dict[str, DesktopAccountSlot] = {}
        if not self._accounts_dir.is_symlink() and self._accounts_dir.is_dir():
            for path in self._accounts_dir.iterdir():
                if is_desktop_account_key(path.name) and not path.is_symlink() and path.is_dir():
                    self.accounts[path.name] = self._new_slot(path.name)

    def _new_slot(self, account_key: str) -> DesktopAccountSlot:
        return DesktopAccountSlot(
            replace(self._runtime_paths, storage_root=self._accounts_dir / account_key),
            account_key,
        )

    # LEGACY_COMPAT: Single-account Desktop Helper preferences at the unkeyed root.
    # Legacy format: An unkeyed native_config.json and Matrix session; selected only for a missing keyed config.
    # Last legacy release: v2026.12.132 for the helper; v2026.12.133 introduced keyed slots. The CLI still uses the unkeyed root.
    # Handling: Seed browser and capture for the same Matrix account and pinned controller without restoring a pairing or grants.
    # Coverage: tests/test_desktop_native_accounts.py::test_first_account_setup_keeps_legacy_browser_and_capture_settings.
    def legacy_setup_preferences(
        self,
        slot: DesktopAccountSlot,
        entry: NativeControllerEntry,
    ) -> NativeDesktopConfig | None:
        """Find the prior preferences when recreating a known account and controller."""
        if slot.config is not None or slot.config_error is not None:
            return None
        state, identity = saved_session_identity(slot.runtime_paths)
        if state != "ready" or not slot.session_matches(identity):
            return None
        state, identity = saved_session_identity(self._runtime_paths)
        if state != "ready" or not slot.session_matches(identity):
            return None
        try:
            legacy = load_native_config(native_config_path(self._runtime_paths.storage_root))
        except NativeConfigError:
            return None
        return legacy if any(saved.controller == entry.controller for saved in legacy.controllers) else None

    def resolve(self, account_key: str, *, create: bool = False) -> DesktopAccountSlot:
        """Find a slot or prepare an unpublished destination for a first write."""
        path = self._accounts_dir / account_key
        if self._accounts_dir.is_symlink() or path.is_symlink():
            raise NativeProtocolError("invalid_request", "Desktop account storage must not be a symbolic link.")
        if (slot := self.accounts.get(account_key)) is not None:
            return slot
        if create:
            return self._new_slot(account_key)
        raise NativeProtocolError("account_not_found", "No desktop account has that account_key.")


def session_conflict() -> NativeProtocolError:
    """A slot's saved identity disagrees with its storage key."""
    return NativeProtocolError("session_conflict", "The saved Matrix session belongs to another account.")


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
