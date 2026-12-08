"""Startup-pinned database settings for session storage and workflow runs."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.config.database import resolve_store_database

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "PinnedDatabaseSettings",
    "clear_pinned_database_settings",
    "get_pinned_database_settings",
    "pending_database_restart",
    "pin_database_settings",
]


@dataclass(frozen=True, slots=True)
class PinnedDatabaseSettings:
    """The two store settings resolved at application startup."""

    session_storage: ResolvedStoreDatabase
    workflow_runs: ResolvedStoreDatabase


def _resolve_settings(config: Config, runtime_paths: RuntimePaths) -> PinnedDatabaseSettings:
    return PinnedDatabaseSettings(
        session_storage=resolve_store_database(config, runtime_paths, "session_storage"),
        workflow_runs=resolve_store_database(config, runtime_paths, "workflow_runs"),
    )


_PINNED_SETTINGS: dict[Path, PinnedDatabaseSettings] = {}
_PINNED_SETTINGS_LOCK = threading.Lock()


def pin_database_settings(config: Config, runtime_paths: RuntimePaths) -> PinnedDatabaseSettings:
    """Resolve both stores before publishing their startup settings together."""
    settings = _resolve_settings(config, runtime_paths)
    root = runtime_paths.storage_root.resolve()
    with _PINNED_SETTINGS_LOCK:
        _PINNED_SETTINGS[root] = settings
    return settings


def get_pinned_database_settings(runtime_paths: RuntimePaths) -> PinnedDatabaseSettings | None:
    """Return this storage root's in-force settings, if startup pinned them."""
    root = runtime_paths.storage_root.resolve()
    with _PINNED_SETTINGS_LOCK:
        return _PINNED_SETTINGS.get(root)


def clear_pinned_database_settings(runtime_paths: RuntimePaths) -> None:
    """Withdraw this storage root's settings when its runtime shuts down."""
    root = runtime_paths.storage_root.resolve()
    with _PINNED_SETTINGS_LOCK:
        _PINNED_SETTINGS.pop(root, None)


def pending_database_restart(config: Config, runtime_paths: RuntimePaths) -> bool:
    """Report saved changes without affecting the in-force settings or reading inert SQLite overrides."""
    pinned = get_pinned_database_settings(runtime_paths)
    if pinned is None:
        return False
    try:
        return pinned != _resolve_settings(config, runtime_paths)
    except ValueError:
        # A saved, unresolvable PostgreSQL configuration cannot match the running one.
        return True
