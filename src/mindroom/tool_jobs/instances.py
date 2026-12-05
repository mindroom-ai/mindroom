"""The tool-job state of each running instance, owned by its coordinator and keyed by storage root."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.config.models import BackgroundToolJobsConfig
    from mindroom.constants import RuntimePaths
    from mindroom.tool_jobs.runtime import ToolJobRuntime

__all__ = [
    "ToolJobInstance",
    "background_runtime_scope",
    "get_background_runtime",
    "pin_background_tool_jobs",
    "release_background_tool_jobs",
    "tool_job_instance",
]


@dataclass
class ToolJobInstance:
    """One running instance's startup setting and, when it runs background jobs, its recovered runtime."""

    settings: BackgroundToolJobsConfig
    runtime: ToolJobRuntime | None = None


_instances: dict[Path, ToolJobInstance] = {}


_SCOPED_RUNTIME: ContextVar[tuple[RuntimePaths, ToolJobRuntime | None] | None] = ContextVar(
    "scoped_tool_job_runtime",
    default=None,
)


@contextmanager
def background_runtime_scope(runtime_paths: RuntimePaths, runtime: ToolJobRuntime | None) -> Iterator[None]:
    """Use only this invocation's jobs, masking the managed instance even when no jobs are present."""
    token = _SCOPED_RUNTIME.set((runtime_paths, runtime))
    try:
        yield
    finally:
        _SCOPED_RUNTIME.reset(token)


def get_background_runtime(runtime_paths: RuntimePaths) -> ToolJobRuntime | None:
    """Find the scoped or managed runtime for one storage root, if present."""
    if (scoped := _SCOPED_RUNTIME.get()) is not None:
        return scoped[1] if scoped[0] == runtime_paths else None
    return instance.runtime if (instance := tool_job_instance(runtime_paths)) is not None else None


def tool_job_instance(runtime_paths: RuntimePaths) -> ToolJobInstance | None:
    """Find the running instance of one storage root, if any."""
    return _instances.get(runtime_paths.storage_root)


def pin_background_tool_jobs(config: Config, runtime_paths: RuntimePaths) -> ToolJobInstance:
    """Start an instance with a frozen copy of the authored setting, replacing whatever a stopped one left."""
    instance = ToolJobInstance(config.background_tool_jobs.model_copy(deep=True))
    _instances[runtime_paths.storage_root] = instance
    return instance


def release_background_tool_jobs(runtime_paths: RuntimePaths, instance: ToolJobInstance) -> None:
    """Withdraw a stopped instance's setting and runtime together, unless a newer instance replaced it."""
    if _instances.get(runtime_paths.storage_root) is instance:
        del _instances[runtime_paths.storage_root]
