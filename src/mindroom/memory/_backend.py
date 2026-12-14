"""Resolve the selected memory provider without opening storage."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.memory.config import create_memory_instance

from ._mem0_backend import Mem0MemoryBackend
from .contracts import MemoryBackendUnavailableError
from .file_backend import FileMemoryBackend

if TYPE_CHECKING:
    from mindroom.config.memory import MemoryBackend
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.plugins import ConfigPlugins

    from .contracts import MemoryProvider

__all__ = ["resolve_memory_backend"]


def resolve_memory_backend(
    backend: MemoryBackend,
    runtime_paths: RuntimePaths,
    *,
    plugins: ConfigPlugins | None = None,
) -> MemoryProvider | None:
    """Resolve the backend of an agent, or of the team its members form; None disables memory."""
    if backend == "none":
        return None
    if backend == "file":
        return FileMemoryBackend()
    if backend == "mem0":
        return Mem0MemoryBackend(create_memory=create_memory_instance)
    if backend.startswith("plugin:"):
        if plugins is None or plugins.runtime_paths != runtime_paths or (owner := plugins.generation.memory) is None:
            raise MemoryBackendUnavailableError
        return owner.backend(backend.removeprefix("plugin:"), plugins)
    msg = f"Unknown memory backend: {backend}"
    raise ValueError(msg)
