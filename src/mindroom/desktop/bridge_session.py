"""Open, start, and close one Desktop bridge run, shared by the app helper and the terminal."""

from __future__ import annotations

import asyncio
import time
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from nio import AuthenticatedToDeviceEvent

from mindroom.desktop.bridge import DesktopBridge, DesktopBridgePolicy, DesktopControllerPolicy
from mindroom.desktop.command_journal import controller_journal_key, desktop_journal_path
from mindroom.desktop.filesystem import DesktopFilesystem
from mindroom.desktop.native_config import require_supported_local_access
from mindroom.desktop.os_safety import is_protected_system_app
from mindroom.desktop.provider import LocalDesktopProvider
from mindroom.desktop.session import open_desktop_client, prepare_desktop_client
from mindroom.desktop.shell import DesktopShell
from mindroom.desktop.transport import DesktopTransport
from mindroom.logging_config import get_logger
from mindroom.matrix.olm_to_device import resolve_pinned_device

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping

    import nio

    from mindroom.constants import RuntimePaths
    from mindroom.desktop.browser_contract import NativeBrowserProvider
    from mindroom.desktop.browser_extension_hub import BrowserExtensionHub
    from mindroom.desktop.local_browser_runtime import CDPTargetClassifications
    from mindroom.desktop.native_config import NativeDesktopConfig
    from mindroom.desktop.overlay import DesktopOverlay
    from mindroom.desktop.session import DesktopMatrixSession, DesktopOwnedSession
    from mindroom.desktop.shell import DesktopApprovalInterlock
    from mindroom.matrix.device_identity import PinnedMatrixDevice

logger = get_logger(__name__)


class DesktopWorkerStoppedError(RuntimeError):
    """A bridge worker ended on its own while its session was still open."""

    def __init__(self) -> None:
        super().__init__("A desktop worker stopped unexpectedly.")


async def _verify_controller_device(client: nio.AsyncClient, controller: PinnedMatrixDevice) -> None:
    """Check one pinned controller's current identity on Matrix."""
    await resolve_pinned_device(client, controller)


async def _verify_controller_then_publish_keys(client: nio.AsyncClient, controller: PinnedMatrixDevice) -> None:
    """Check the pinned controller's current identity before publishing this device's encryption keys."""
    await resolve_pinned_device(client, controller)
    await prepare_desktop_client(client)


def _controller_policies_from_config(config: NativeDesktopConfig) -> tuple[DesktopControllerPolicy, ...]:
    """Build per-controller bridge policies from a saved native configuration."""
    return tuple(
        DesktopControllerPolicy(
            controller=entry.controller,
            allowed_requester_ids=frozenset(entry.allowed_requester_ids),
            allowed_agent_names=frozenset(entry.allowed_agent_names),
            pairing_id=entry.pairing_id,
        )
        for entry in config.controllers
    )


@dataclass(frozen=True, slots=True)
class DesktopBridgeSessionDeps:
    """Matrix effects of a bridge session, replaced by offline tests."""

    open_client: Callable[
        [DesktopMatrixSession, RuntimePaths, Mapping[str, str] | None],
        Awaitable[DesktopOwnedSession],
    ] = open_desktop_client
    prepare_client: Callable[[nio.AsyncClient, PinnedMatrixDevice], Awaitable[None]] = (
        _verify_controller_then_publish_keys
    )
    verify_controller: Callable[[nio.AsyncClient, PinnedMatrixDevice], Awaitable[None]] = _verify_controller_device


@dataclass(eq=False)
class DesktopBridgeSession:
    """One started Desktop run; its caller supervises `workers`, and `close` stops and releases the run."""

    bridge: DesktopBridge
    browser: NativeBrowserProvider | None
    workers: tuple[asyncio.Task[None], ...]
    _resources: AsyncExitStack = field(repr=False)
    _deps: DesktopBridgeSessionDeps = field(default_factory=DesktopBridgeSessionDeps, repr=False)
    _closing: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _live: bool = field(default=True, init=False, repr=False)

    async def verify_controller(self, controller: PinnedMatrixDevice) -> None:
        """Verify one pinned controller device on this live Matrix client."""
        await self._deps.verify_controller(self.bridge.client, controller)

    def update_controllers(self, config: NativeDesktopConfig) -> dict[str, object]:
        """Hot-reload the live bridge's controller policies from saved config."""
        return self.bridge.update_controllers(_controller_policies_from_config(config))

    @property
    def live(self) -> bool:
        """Whether the bridge's local state is current; false once close has stopped it and drained its workers."""
        return self._live

    async def close(self) -> None:
        """Stop the bridge, then release what start acquired, in reverse order.

        The first call starts the teardown eagerly, so admission, new execution, control, and shell access end
        before it first yields, as a direct `bridge.stop()` would.
        Concurrent and repeated calls share one close and its outcome, and a cancelled caller does not cut it short.
        """
        if self._closing is None:
            self._closing = asyncio.eager_task_factory(asyncio.get_running_loop(), self._stop_and_release())
        await asyncio.shield(self._closing)

    async def _stop_and_release(self) -> None:
        # Native input runs in threads, so cancelling a worker cannot stop it: the bridge first ends shell access,
        # waits for the active action, and gives recorded replies a bounded final delivery, and only then do the
        # workers stop and the journal, device lease, and session go.
        await self.bridge.stop()
        for worker in self.workers:
            worker.cancel()
        await asyncio.gather(*self.workers, return_exceptions=True)
        self._live = False
        # Every release is attempted even when an earlier one raises; the last failure is this close's outcome.
        await self._resources.aclose()


async def start_desktop_bridge_session(
    config: NativeDesktopConfig,
    saved_session: DesktopMatrixSession,
    *,
    runtime_paths: RuntimePaths,
    http_headers: Mapping[str, str] | None,
    control_lease_seconds: int | None = None,
    shell_auto_approve_seconds: int | None = None,
    preserved_controller_keys: frozenset[str] = frozenset(),
    defer_legacy_import: bool = False,
    extension_hub: BrowserExtensionHub | None = None,
    cdp_instances: dict[str, CDPTargetClassifications] | None = None,
    approval_interlock: DesktopApprovalInterlock | None = None,
    on_foreground_yield_changed: Callable[[bool], None] | None = None,
    overlay_factory: Callable[[LocalDesktopProvider], DesktopOverlay] | None = None,
    deps: DesktopBridgeSessionDeps | None = None,
) -> DesktopBridgeSession:
    """Open Matrix, build exactly the saved capabilities, admit commands, verify the controller, then start the workers.

    Each resource registers its release as soon as it exists, so a failure at any step releases what was acquired;
    a run that never started its workers is not stopped, so nothing is delivered before the controller is verified.
    A control lease grants app input from the start and a shell grant auto-approves commands from the start;
    without them the run is observe-only and every shell command needs a local decision.
    """
    deps = deps or DesktopBridgeSessionDeps()
    resources = AsyncExitStack()
    try:
        owner = await deps.open_client(saved_session, runtime_paths, http_headers)
        # Closing the owner releases the durable source lease before its HTTP connection.
        resources.push_async_callback(owner.close)
        client = owner.client
        lease_expires_at_ms = (
            None if control_lease_seconds is None else round((time.time() + control_lease_seconds) * 1000)
        )
        bridge, browser = await _build_bridge(
            config,
            client=client,
            runtime_paths=runtime_paths,
            resources=resources,
            control_lease_expires_at_ms=lease_expires_at_ms,
            preserved_controller_keys=preserved_controller_keys,
            defer_legacy_import=defer_legacy_import,
            extension_hub=extension_hub,
            cdp_instances=cdp_instances,
            approval_interlock=approval_interlock,
            on_foreground_yield_changed=on_foreground_yield_changed,
            overlay_factory=overlay_factory,
        )
        if shell_auto_approve_seconds is not None:
            for entry in config.controllers:
                bridge.grant_local_shell(
                    shell_auto_approve_seconds,
                    controller_key=controller_journal_key(entry.controller),
                )
        client.add_to_device_callback(bridge.on_to_device_event, AuthenticatedToDeviceEvent)
        resources.callback(client.to_device_callbacks.remove, client.to_device_callbacks[-1])
        for entry in config.controllers[1:]:
            await deps.verify_controller(client, entry.controller)
        await deps.prepare_client(client, config.controller)
        transport = DesktopTransport(owner.source, wait_for_capacity=bridge.wait_for_capacity)
        workers = (
            asyncio.create_task(bridge.run(), name="desktop_workers"),
            asyncio.create_task(transport.run(), name="desktop_transport"),
        )
    except BaseException:
        try:
            await resources.aclose()
        except Exception:
            # The startup failure is the outcome; a release that also failed is secondary.
            logger.exception("desktop_bridge_session_rollback_failed")
        raise
    return DesktopBridgeSession(bridge, browser, workers, resources, deps)


async def _stage_installed_browser_extension() -> None:
    from mindroom.desktop.browser_extension_install import sync_installed_browser_extension  # noqa: PLC0415

    worker = asyncio.create_task(asyncio.to_thread(sync_installed_browser_extension))
    try:
        await asyncio.shield(worker)
    except asyncio.CancelledError:
        # The slot and its lock must outlive any write from this cancelled startup.
        drained = asyncio.gather(worker, return_exceptions=True)
        while not drained.done():
            with suppress(asyncio.CancelledError):
                await asyncio.shield(drained)
        raise


async def _build_bridge(
    config: NativeDesktopConfig,
    *,
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
    resources: AsyncExitStack,
    control_lease_expires_at_ms: int | None,
    preserved_controller_keys: frozenset[str] = frozenset(),
    defer_legacy_import: bool = False,
    extension_hub: BrowserExtensionHub | None = None,
    cdp_instances: dict[str, CDPTargetClassifications] | None = None,
    approval_interlock: DesktopApprovalInterlock | None = None,
    on_foreground_yield_changed: Callable[[bool], None] | None = None,
    overlay_factory: Callable[[LocalDesktopProvider], DesktopOverlay] | None = None,
) -> tuple[DesktopBridge, NativeBrowserProvider | None]:
    """Build the saved capabilities and their bridge, registering each provider's release on `resources`.

    Only selected apps construct the GUI provider, so folder and shell runs need no GUI runtime; browser control needs it.
    Folder and shell access are refused before anything is built on a computer without POSIX.
    Stopping the bridge closes its shell and closing it closes its folders; their own releases cover a build that failed first.
    """
    require_supported_local_access(config)
    filesystem = None
    if config.files.roots:
        filesystem = DesktopFilesystem(config.files.roots)
        resources.callback(filesystem.close)
    browser: NativeBrowserProvider | None = None
    if config.browser.enabled:
        from mindroom.desktop.local_browser import build_desktop_browser_provider  # noqa: PLC0415

        extension_mode = config.browser.mode == "extension"
        if extension_mode:
            # Starting the relay for status or inspection must not modify the unpacked extension.
            await _stage_installed_browser_extension()

        resolved_hub = extension_hub
        if extension_mode and resolved_hub is None:
            from pathlib import Path  # noqa: PLC0415

            from mindroom.desktop.browser_extension_hub import BrowserExtensionHub  # noqa: PLC0415

            raw_socket = runtime_paths.env_value("MINDROOM_BROWSER_RELAY_SOCKET")
            resolved_hub = BrowserExtensionHub(
                socket_path=Path(raw_socket).expanduser() if raw_socket else None,
            )
            try:
                await resolved_hub.start()
            except (OSError, RuntimeError) as exc:
                logger.warning(
                    "desktop_browser_extension_hub_start_failed",
                    socket_path=str(resolved_hub.socket_path),
                    error=str(exc),
                )
            resources.push_async_callback(resolved_hub.stop)
        browser = build_desktop_browser_provider(
            config.browser,
            output_dir=runtime_paths.storage_root / "desktop-browser",
            extension_hub=resolved_hub,
            scoped_extension_cleanup=extension_hub is not None,
            filesystem=filesystem,
            cdp_instances=cdp_instances,
        )
        resources.push_async_callback(browser.close)
    allowed_app_ids = frozenset(app_id for app_id in config.allowed_app_ids if not is_protected_system_app(app_id))
    if blocked_apps := sorted(set(config.allowed_app_ids) - allowed_app_ids):
        logger.warning("desktop_protected_security_apps_filtered", app_ids=blocked_apps)
    provider = (
        LocalDesktopProvider(
            allowed_app_ids=allowed_app_ids,
            max_screenshot_width=config.capture.max_screenshot_width,
            jpeg_quality=config.capture.jpeg_quality,
        )
        if allowed_app_ids
        else None
    )
    shell = None
    if config.shell.enabled:
        # Login-shell capture needs pwd, so only runs that passed the POSIX check import it.
        from mindroom.desktop.login_environment import capture_login_environment  # noqa: PLC0415

        shell = DesktopShell(environment=await capture_login_environment(), approval_interlock=approval_interlock)
        resources.push_async_callback(shell.close)
    journal_path = desktop_journal_path(runtime_paths.storage_root)
    bridge = DesktopBridge(
        client=client,
        provider=provider,
        policy=DesktopBridgePolicy(
            controller=config.controller,
            allowed_requester_ids=frozenset(config.allowed_requester_ids),
            allowed_agent_names=frozenset(config.allowed_agent_names),
            allowed_app_ids=allowed_app_ids,
            allow_control=control_lease_expires_at_ms is not None,
            control_lease_expires_at_ms=control_lease_expires_at_ms,
            browser_enabled=config.browser.enabled,
            allowed_file_roots=config.files.roots,
            shell_enabled=config.shell.enabled,
            controllers=_controller_policies_from_config(config),
        ),
        browser_provider=browser,
        filesystem=filesystem,
        shell=shell,
        approval_interlock=approval_interlock,
        on_foreground_yield_changed=on_foreground_yield_changed,
        preserved_controller_keys=preserved_controller_keys,
        journal_path=journal_path,
        legacy_journal_path=None if defer_legacy_import else journal_path.with_name("command_journal.json"),
    )
    resources.callback(bridge.close)
    if overlay_factory is not None and provider is not None:
        bridge.overlay = overlay_factory(provider)
    return bridge, browser


async def first_worker_exit(workers: Collection[asyncio.Task[None]]) -> BaseException:
    """Wait until the first worker ends and return why; one that returns normally stopped unexpectedly.

    A cancelled worker cancels the caller too, since its `exception()` raises `CancelledError`.
    """
    done, _ = await asyncio.wait(workers, return_when=asyncio.FIRST_COMPLETED)
    for worker in done:
        if (failure := worker.exception()) is not None:
            return failure
    return DesktopWorkerStoppedError()


__all__ = [
    "DesktopBridgeSession",
    "DesktopBridgeSessionDeps",
    "DesktopWorkerStoppedError",
    "first_worker_exit",
    "start_desktop_bridge_session",
]
