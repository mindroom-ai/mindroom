"""Resolve the selected memory provider without opening storage."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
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

__all__ = ["PromptMemoryOverlap", "memory_provider_behavior", "resolve_memory_backend"]


class PromptMemoryOverlap(Enum):
    """When recall can run alongside agent construction."""

    SERIAL = auto()
    AFTER_BUILD = auto()
    PARALLEL = auto()
    WHEN_WORKSPACE_READY = auto()

    @property
    def is_parallel(self) -> bool:
        """Return whether recall and build can overlap without a workspace check."""
        return self is PromptMemoryOverlap.PARALLEL

    @property
    def requires_build(self) -> bool:
        """Return whether recall needs the completed build to authorize the read."""
        return self is PromptMemoryOverlap.AFTER_BUILD

    @property
    def needs_workspace_check(self) -> bool:
        """Return whether overlap depends on workspace readiness."""
        return self is PromptMemoryOverlap.WHEN_WORKSPACE_READY


@dataclass(frozen=True)
class _ProviderBehavior:
    """Host orchestration and safeguards, not capabilities supplied by plugins."""

    prompt_overlap: PromptMemoryOverlap = PromptMemoryOverlap.SERIAL
    defers_solo_completed_conversation: bool = False
    uses_host_similar_lookup: bool = False
    uses_core_embedder_degradation: bool = False
    enforces_mem0_extraction_policy: bool = False
    enforces_mem0_add_policy: bool = False


_DEFAULT_BEHAVIOR = _ProviderBehavior()
_BUILTIN_BEHAVIOR = {
    "none": _DEFAULT_BEHAVIOR,
    "file": _ProviderBehavior(
        prompt_overlap=PromptMemoryOverlap.WHEN_WORKSPACE_READY,
        defers_solo_completed_conversation=True,
        uses_host_similar_lookup=True,
        uses_core_embedder_degradation=True,
    ),
    "graph": _ProviderBehavior(
        prompt_overlap=PromptMemoryOverlap.AFTER_BUILD,
        defers_solo_completed_conversation=True,
        uses_core_embedder_degradation=True,
    ),
    "mem0": _ProviderBehavior(
        prompt_overlap=PromptMemoryOverlap.PARALLEL,
        uses_host_similar_lookup=True,
        uses_core_embedder_degradation=True,
        enforces_mem0_extraction_policy=True,
        enforces_mem0_add_policy=True,
    ),
}


def memory_provider_behavior(selector: MemoryBackend) -> _ProviderBehavior:
    """Read host behavior without resolving or opening the selected provider."""
    return _BUILTIN_BEHAVIOR.get(selector, _DEFAULT_BEHAVIOR)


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
    if backend == "graph":
        from ._graph_backend import GraphMemoryBackend  # noqa: PLC0415 - keep the graph runtime lazy

        return GraphMemoryBackend()
    if backend.startswith("plugin:"):
        if plugins is None or plugins.runtime_paths != runtime_paths or (owner := plugins.generation.memory) is None:
            raise MemoryBackendUnavailableError
        return owner.backend(backend.removeprefix("plugin:"), plugins)
    msg = f"Unknown memory backend: {backend}"
    raise ValueError(msg)
