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
    ) -> PluginReloadResult | None:
        """Reload only if no newer publication consumed the watcher's edits."""


@dataclass
class _PendingPluginReload:
    """Debounced file edits and their bounded retry budget for one watch revision."""

    watch_state_revision: int
    backoff_seconds: tuple[float, ...]
    paths: set[Path] = field(default_factory=set)
    last_change_at: float | None = None
    retry_count: int = 0
    retry_after: float | None = None

    def reset_backoff(self) -> None:
        self.retry_count = 0
        self.retry_after = None

    def _clear(self) -> None:
        self.paths.clear()
        self.last_change_at = None
        self.reset_backoff()

    def sync_revision(self, revision: int) -> bool:
        if self.watch_state_revision == revision:
            return False
        self.watch_state_revision = revision
        self._clear()
        return True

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
            )
        except PluginReloadDeferredError as exc:
            if self.sync_revision(orchestrator.plugin_watch.revision):
                return
            if self.retry_count < len(self.backoff_seconds):
                self.paths.update(changed_paths)
                delay = self.backoff_seconds[self.retry_count]
                self.retry_after = loop.time() + delay
                self.retry_count += 1
                logger.warning("Plugin reload deferred; retrying", retry_in_seconds=delay, error=str(exc))
            else:
                self._clear()
                logger.error("Plugin reload retry budget exhausted; waiting for a new edit", error=str(exc))  # noqa: TRY400
        else:
            self._clear()


async def watch_plugins_task(
    orchestrator: _PluginWatcherRuntime,
    *,
    backoff_seconds: tuple[float, ...] | None = None,
) -> None:
    """Watch configured plugin roots and hot-reload them after debounced edits."""
    watch_state = orchestrator.plugin_watch
    loop = asyncio.get_running_loop()

    while not orchestrator.running:  # noqa: ASYNC110
        await asyncio.sleep(0.1)

    watch_state.sync_roots(orchestrator.config)
    pending = _PendingPluginReload(
        watch_state.revision,
        WATCH_DEFERRED_RELOAD_BACKOFF_SECONDS if backoff_seconds is None else backoff_seconds,
    )

    # Runs until cancelled: a supervised loop that returned would be restarted.
    while True:
        await asyncio.sleep(file_watcher.WATCH_SCAN_INTERVAL_SECONDS)

        try:
            if not orchestrator.running:
                continue

            configured_roots = watch_state.sync_roots(orchestrator.config)
            pending.sync_revision(watch_state.revision)
            pending.paths = _filter_pending_plugin_changes(pending.paths, configured_roots)
            if not pending.paths:
                pending.reset_backoff()
            changed_paths = await _collect_plugin_root_changes(configured_roots, watch_state.last_snapshot_by_root)
            if pending.sync_revision(watch_state.revision):
                continue

            if changed_paths:
                pending.paths.update(changed_paths)
                pending.last_change_at = loop.time()
                pending.reset_backoff()
            elif pending.is_due(loop.time()):
                await pending.reload(orchestrator, loop)
        except Exception:
            pending.reset_backoff()
            logger.exception("Exception during plugin watcher callback - continuing to watch")


def _filter_pending_plugin_changes(
    pending_changes: set[Path],
    configured_roots: tuple[Path, ...],
) -> set[Path]:
    """Drop pending changes for roots that are no longer configured."""
    return {path for path in pending_changes if _path_is_under_any_root(path, configured_roots)}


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
