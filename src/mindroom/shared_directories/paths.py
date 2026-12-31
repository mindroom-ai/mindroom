"""Where an agent's tools see a shared directory."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from mindroom.api.sandbox_exec import runner_storage_root
from mindroom.config.worker_backend import worker_backend_kind
from mindroom.runtime_env_policy import SANDBOX_RUNTIME_ENV_BY_KEY
from mindroom.shared_directories.store import (
    is_shareable_agent,
    load_shared_directories,
    pending_shared_directory_invitations,
    shared_directory_access,
    shared_directory_relative_path,
)
from mindroom.shared_directories.tool_roots import SharedDirectoryRoot
from mindroom.tool_system.placement import sandbox_proxy_config, tool_placement
from mindroom.tool_system.worker_routing import SHARED_DIRECTORIES_DIRNAME
from mindroom.workers.runtime import worker_visible_storage_root

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.shared_directories.store import SharedDirectory

__all__ = [
    "agent_reads_shares_in_worker",
    "agent_shared_directory_views",
    "describe_agent_pending_invitations",
    "describe_agent_shared_directories",
    "shared_directory_roots",
]

_SHARE_READING_TOOLS = ("shell", "filesystem")


def agent_reads_shares_in_worker(config: Config, runtime_paths: RuntimePaths, agent_name: str) -> bool:
    """Return whether the agent's file-reading tools run in a dedicated worker that mounts its shares."""
    if agent_name not in config.agents or worker_visible_storage_root(runtime_paths) is None:
        return False
    # Imported here: tool construction reads shared directory roots, and agent tool resolution reaches tool construction.
    from mindroom.tool_system.agent_tools import resolve_agent_tools  # noqa: PLC0415
    from mindroom.tool_system.plugins import config_plugins  # noqa: PLC0415

    tools = config_plugins(config, runtime_paths).tools
    agent_tools = resolve_agent_tools(config, agent_name, tools)
    placement = tool_placement(runtime_paths, tools)
    return any(
        agent_tools.ordinary_tool_route(tool_name, placement) is True
        for tool_name in agent_tools.tool_names
        if tool_name in _SHARE_READING_TOOLS
    )


def _shared_directory_view_path(runtime_paths: RuntimePaths, directory: SharedDirectory, *, in_worker: bool) -> Path:
    """Return the path of one shared directory as the agent's tools see it."""
    worker_root = worker_visible_storage_root(runtime_paths) if in_worker else None
    root = worker_root if worker_root is not None else runtime_paths.storage_root
    return root / shared_directory_relative_path(directory.owner, directory.name)


@dataclass(frozen=True, slots=True)
class _SharedDirectoryView:
    """One shared directory as an agent sees it: where its tools find it and whether it may write there."""

    directory: SharedDirectory
    path: Path
    writable: bool


def agent_shared_directory_views(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
) -> tuple[_SharedDirectoryView, ...]:
    """Return the shared directories one agent owns or joined, at the paths its tools see and with its access."""
    reachable = [
        (directory, access)
        for directory in load_shared_directories(runtime_paths)
        if (access := shared_directory_access(directory, (agent_name,), partial(is_shareable_agent, config)))
        is not None
    ]
    if not reachable:
        return ()
    in_worker = agent_reads_shares_in_worker(config, runtime_paths, agent_name)
    return tuple(
        _SharedDirectoryView(
            directory=directory,
            path=_shared_directory_view_path(runtime_paths, directory, in_worker=in_worker),
            writable=access,
        )
        for directory, access in reachable
    )


def describe_agent_shared_directories(config: Config, runtime_paths: RuntimePaths, agent_name: str) -> tuple[str, ...]:
    """Describe each shared directory one agent reaches by its path, owner, and access."""
    return tuple(
        f"`{view.path}` "
        f"({'yours' if view.directory.owner == agent_name else f'from {view.directory.owner}'}, "
        f"{'read-write' if view.writable else 'read-only'})"
        for view in agent_shared_directory_views(config, runtime_paths, agent_name)
    )


def describe_agent_pending_invitations(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
) -> tuple[str, ...]:
    """Name each invitation waiting for one agent by its owner, directory, and access only, never by path."""
    return tuple(
        f"`{directory.owner}/{directory.name}` ({'read-write' if invitation.access == 'write' else 'read-only'})"
        for directory, invitation in pending_shared_directory_invitations(config, runtime_paths, agent_name)
    )


def _real_subdirectories(directory: Path) -> list[str]:
    with os.scandir(directory) as entries:
        return sorted(entry.name for entry in entries if entry.is_dir(follow_symlinks=False))


def _mounted_roots(root: Path) -> tuple[SharedDirectoryRoot, ...]:
    # A dedicated worker mounts exactly the directories its agents own or joined, read-only where they may only read;
    # the shared sidecar sees every directory.
    if not root.is_dir():
        return ()
    roots: list[SharedDirectoryRoot] = []
    for owner in _real_subdirectories(root):
        for name in _real_subdirectories(root / owner):
            path = root / owner / name
            writable = not os.statvfs(path).f_flag & os.ST_RDONLY
            roots.append(SharedDirectoryRoot(path=path, writable=writable))
    return tuple(roots)


def _primary_tools_reach_shared_directories(runtime_paths: RuntimePaths) -> bool:
    """Return whether path tools in the primary process may use shared directories in this runtime."""
    # Workers write shared directories, and filesystem lists and searches by path after checking it, so worker
    # code could swap an entry for a link that a primary-process search would follow into primary-only storage.
    return not (worker_backend_kind(runtime_paths).dedicated or sandbox_proxy_config(runtime_paths).proxy_url)


def shared_directory_roots(
    config: Config | None,
    runtime_paths: RuntimePaths,
    agent_name: str | None,
) -> tuple[SharedDirectoryRoot, ...]:
    """Return the shared directories one agent's path tools may use in this runtime."""
    if runtime_paths.env_flag(SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"]):
        return _mounted_roots(runner_storage_root(runtime_paths) / SHARED_DIRECTORIES_DIRNAME)
    if config is None or agent_name is None or not _primary_tools_reach_shared_directories(runtime_paths):
        return ()
    return tuple(
        SharedDirectoryRoot(path=view.path, writable=view.writable)
        for view in agent_shared_directory_views(config, runtime_paths, agent_name)
    )
