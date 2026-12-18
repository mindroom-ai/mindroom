"""Workspace and delegation placement helpers for worker backends."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.config.worker_backend import scratch_workers_enabled, worker_backend_kind

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.constants import RuntimePaths

__all__ = [
    "requests_dedicated_worker",
    "worker_mounts_agent_workspace",
]

# Set on the primary when its shared static runner mounts the agents' storage rather than only its own scratch space.
_STATIC_RUNNER_AGENT_STORAGE_ENV = "MINDROOM_STATIC_RUNNER_AGENT_STORAGE"


def requests_dedicated_worker(args: Mapping[str, object]) -> bool:
    """Whether a fresh delegation explicitly selects a dedicated worker or requests a sandbox."""
    return args.get("dedicated_worker") is True or args.get("sandbox") is True or args.get("mount_dir") is not None


def worker_mounts_agent_workspace(runtime_paths: RuntimePaths) -> bool:
    """Return whether worker-routed tool calls see the agent's workspace rather than runner scratch storage."""
    return not scratch_workers_enabled(runtime_paths) and (
        worker_backend_kind(runtime_paths).dedicated or runtime_paths.env_flag(_STATIC_RUNNER_AGENT_STORAGE_ENV)
    )
