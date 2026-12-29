"""Plugin watcher loop and snapshot state for the orchestrator."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from mindroom import file_watcher
from mindroom.logging_config import get_logger
from mindroom.tool_system.plugins import get_configured_plugin_roots

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.plugins import PluginReloadResult

__all__ = [
    "WATCH_DEFERRED_RELOAD_BACKOFF_SECONDS",
    "PluginReloadDeferredError",
    "PluginWatchState",
    "watch_plugins_task",
]

logger = get_logger(__name__)
WATCH_DEFERRED_RELOAD_BACKOFF_SECONDS: tuple[float, ...] = (10.0, 30.0, 60.0)


class PluginReloadDeferredError(RuntimeError):
    """Script interruption blocked publication before any plugin code was loaded."""


@dataclass
class PluginWatchState:
    """Watcher baselines and dirty-state revision for the configured plugin roots."""

    runtime_paths: RuntimePaths
    last_snapshot_by_root: dict[Path, dict[Path, int]] = field(default_factory=dict)
    revision: int = 0

    def sync_roots(self, config: Config) -> tuple[Path, ...]:
        """Drop removed roots and seed baselines for newly configured ones."""
        configured_roots = get_configured_plugin_roots(config, self.runtime_paths)
        _drop_unconfigured_plugin_root_snapshots(configured_roots, self.last_snapshot_by_root)
        for root in configured_roots:
            if root not in self.last_snapshot_by_root:
                self.last_snapshot_by_root[root] = file_watcher.tree_snapshot(root)
        return configured_roots

    def capture(self, config: Config) -> tuple[tuple[Path, ...], dict[Path, dict[Path, int]]]:
        """Return the configured roots and their current snapshots without committing them."""
        configured_roots = get_configured_plugin_roots(config, self.runtime_paths)
        return configured_roots, _capture_plugin_root_snapshots(configured_roots)

    def replace_snapshots(
        self,
        configured_roots: tuple[Path, ...],
        root_snapshots: dict[Path, dict[Path, int]],
    ) -> None:
        """Replace watcher baselines and clear any stale pending dirty state."""
        _drop_unconfigured_plugin_root_snapshots(configured_roots, self.last_snapshot_by_root)
        for root in configured_roots:
            self.last_snapshot_by_root[root] = root_snapshots[root]
        self.revision += 1


class _PluginWatcherRuntime(Protocol):
    """Minimal orchestrator surface needed by the plugin watcher."""

    running: bool
    config: Config
    plugin_watch: PluginWatchState

    async def reload_plugins_now(
        self,
        *,
        source: str,
        changed_paths: tuple[Path, ...] = (),
        expected_revision: int,
        only_if_idle: bool = False,
    ) -> PluginReloadResult | None:
        """Reload only if no newer publication consumed the watcher's edits."""


@dataclass
class _PendingPluginReload:
    """Debounced file edits and their capped retry backoff for one watch revision."""

    watch_state_revision: int
    paths: set[Path] = field(default_factory=set)
    last_change_at: float | None = None
    retry_count: int = 0
    retry_after: float | None = None

    def reset_backoff(self) -> None:
        self.retry_count = 0
        self.retry_after = None

    def clear(self) -> None:
        self.paths.clear()
        self.last_change_at = None
        self.reset_backoff()

    def sync_revision(self, revision: int) -> bool:
        if self.watch_state_revision == revision:
            return False
        self.watch_state_revision = revision
        self.clear()
        return True

    def retain_configured_paths(self, roots: tuple[Path, ...]) -> None:
        self.paths = {path for path in self.paths if _path_is_under_any_root(path, roots)}
        if not self.paths:
            self.reset_backoff()

    def is_due(self, now: float) -> bool:
        if not self.paths:
            return False
        if self.retry_after is not None:
            return now >= self.retry_after
        return self.last_change_at is not None and now - self.last_change_at >= file_watcher.WATCH_TREE_DEBOUNCE_SECONDS

    async def reload(self, orchestrator: _PluginWatcherRuntime, loop: asyncio.AbstractEventLoop) -> None:
        changed_paths = tuple(sorted(self.paths))
        self.paths.clear()
        try:
            await orchestrator.reload_plugins_now(
                source="watcher",
                changed_paths=changed_paths,
                expected_revision=self.watch_state_revision,
                only_if_idle=self.retry_count > 0,
            )
        except PluginReloadDeferredError as exc:
            if self.sync_revision(orchestrator.plugin_watch.revision):
                return
            backoff = WATCH_DEFERRED_RELOAD_BACKOFF_SECONDS
            delay = backoff[min(self.retry_count, len(backoff) - 1)]
            self.paths.update(changed_paths)
            self.retry_after = loop.time() + delay
            log = logger.warning if self.retry_count < len(backoff) else logger.debug
            log(
                "Plugin reload deferred; retrying when background scripts are idle",
                retry_in_seconds=delay,
                error=str(exc),
            )
            self.retry_count += 1
        except Exception:
            self.clear()
            raise
        else:
            self.clear()


async def watch_plugins_task(
    orchestrator: _PluginWatcherRuntime,
    *,
    shutdown_requested: asyncio.Event | None = None,
) -> None:
    """Watch configured plugin roots and hot-reload them after debounced edits."""
    watch_state = orchestrator.plugin_watch
    loop = asyncio.get_running_loop()

    while not orchestrator.running:  # noqa: ASYNC110
        await asyncio.sleep(0.1)

    watch_state.sync_roots(orchestrator.config)
    pending = _PendingPluginReload(watch_state.revision)

    # Runs until cancelled: a supervised loop that returned would be restarted.
    while True:
        await asyncio.sleep(file_watcher.WATCH_SCAN_INTERVAL_SECONDS)
        if shutdown_requested is not None and shutdown_requested.is_set():
            pending.clear()
            continue

        try:
            if not orchestrator.running:
                continue

            configured_roots = watch_state.sync_roots(orchestrator.config)
            pending.sync_revision(watch_state.revision)
            pending.retain_configured_paths(configured_roots)
            changed_paths = await _collect_plugin_root_changes(configured_roots, watch_state.last_snapshot_by_root)
            if shutdown_requested is not None and shutdown_requested.is_set():
                pending.clear()
                continue
            if pending.sync_revision(watch_state.revision):
                continue

            if changed_paths:
                pending.paths.update(changed_paths)
                pending.last_change_at = loop.time()
                pending.reset_backoff()
            elif pending.is_due(loop.time()):
                await pending.reload(orchestrator, loop)
        except Exception:
            logger.exception("Exception during plugin watcher callback - continuing to watch")


async def _collect_plugin_root_changes(
    configured_roots: tuple[Path, ...],
    last_snapshot_by_root: dict[Path, dict[Path, int]],
) -> set[Path]:
    """Collect edits across all currently configured plugin roots."""
    previous_snapshot_by_root = {root: last_snapshot_by_root.get(root) for root in configured_roots}
    current_snapshots = await asyncio.to_thread(_capture_plugin_root_snapshots, configured_roots)
    changed_paths = set()
    for root in configured_roots:
        current_snapshot = current_snapshots[root]
        previous_snapshot = previous_snapshot_by_root[root]
        if last_snapshot_by_root.get(root) is not previous_snapshot:
            continue
        last_snapshot_by_root[root] = current_snapshot
        if previous_snapshot is None:
            continue
        changed_paths.update(file_watcher.tree_changed_paths(previous_snapshot, current_snapshot))
    return changed_paths


def _capture_plugin_root_snapshots(configured_roots: tuple[Path, ...]) -> dict[Path, dict[Path, int]]:
    """Capture plugin root snapshots away from the event loop."""
    return {root: file_watcher.tree_snapshot(root) for root in configured_roots}


def _drop_unconfigured_plugin_root_snapshots(
    configured_roots: tuple[Path, ...],
    last_snapshot_by_root: dict[Path, dict[Path, int]],
) -> None:
    for root in set(last_snapshot_by_root) - set(configured_roots):
        last_snapshot_by_root.pop(root, None)


def _path_is_under_any_root(path: Path, roots: tuple[Path, ...]) -> bool:
    """Return whether one path belongs to any configured plugin root."""
    return any(path == root or path.is_relative_to(root) for root in roots)
