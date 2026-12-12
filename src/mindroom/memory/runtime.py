"""Loop-local ownership of open memory providers, independent of plugin code publication."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, get_args

from mindroom.background_tasks import run_coroutine_until_complete, wait_for_future_until_complete
from mindroom.config.resolution import memory_plugin_selectors
from mindroom.logging_config import get_logger
from mindroom.memory.contracts import MemoryBackendUnavailableError, MemoryCapabilities, MemoryOperation
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.plugins import validate_memory_plugins

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.config.main import Config
    from mindroom.config.plugin import PluginEntryConfig
    from mindroom.memory.contracts import MemoryProvider
    from mindroom.tool_system.plugins import ConfigPlugins, MemoryFactory, PluginGeneration

__all__ = ["MemoryRuntime", "bind_memory", "retire_memory"]

logger = get_logger(__name__)


@dataclass(slots=True, repr=False)
class _Instance:
    backend: MemoryProvider
    factory: MemoryFactory
    entry_state: tuple[str, bool, bool, object]
    references: int = 0

    def acquire(self, stack: AsyncExitStack) -> None:
        self.references += 1
        stack.push_async_callback(self.release)

    async def release(self) -> None:
        self.references -= 1
        if not self.references:
            # Gather turns even a self-cancelled close task into a result. Cancellation of
            # the waiter still propagates after the provider has finished closing.
            close = asyncio.gather(self._close(), return_exceptions=True)
            (result,) = await wait_for_future_until_complete(close)
            if isinstance(result, BaseException):
                logger.warning("Memory provider close failed")

    async def _close(self) -> None:
        await self.backend.aclose()


class MemoryRuntime:
    """One serving generation's references to its selected providers."""

    def __init__(self, plugins: ConfigPlugins) -> None:
        self.runtime_paths = plugins.runtime_paths
        self.plugin_entries = plugins.plugin_entries
        self.retired = False
        self.stopping = False
        self._instances: dict[str, _Instance] = {}
        self._stack = AsyncExitStack()

    def _instance(self, name: str) -> _Instance:
        if self.retired or name not in self._instances:
            raise MemoryBackendUnavailableError
        return self._instances[name]

    def backend(self, name: str, plugins: ConfigPlugins) -> MemoryProvider:
        """Look up only the exact provider this view was bound to."""
        instance = self._instance(name)
        if plugins.generation.memory is not self or plugins.runtime_paths != self.runtime_paths:
            raise MemoryBackendUnavailableError
        pair = plugins.memory_factories().get(name)
        if pair is None or pair[1] is not instance.factory or pair[0].reload_state() != instance.entry_state:
            raise MemoryBackendUnavailableError
        return instance.backend

    @asynccontextmanager
    async def borrow(self, name: str) -> AsyncIterator[None]:
        """Keep a single provider alive through an operation, even across multiple retirements."""
        instance = self._instance(name)
        instance.references += 1
        try:
            yield
        finally:
            await instance.release()

    async def _open(self, entry: PluginEntryConfig, factory: MemoryFactory) -> _Instance:
        state = entry.reload_state()
        backend = await factory(entry.settings, self.runtime_paths)
        if backend is None or isinstance(backend, type) or not callable(backend.aclose):
            raise TypeError
        # Own the result before inspecting the remaining provider attributes so a
        # malformed but closable instance is released on activation failure too.
        instance = _Instance(backend, factory, state)
        instance.acquire(self._stack)
        if (
            not isinstance(backend.capabilities, MemoryCapabilities)
            or not isinstance(backend.context_label, str)
            or not all(callable(getattr(backend, method)) for method in get_args(MemoryOperation))
        ):
            raise TypeError
        return instance

    async def activate(
        self,
        selected: set[str],
        factories: dict[str, tuple[PluginEntryConfig, MemoryFactory]],
        plugins: ConfigPlugins,
        retain: MemoryRuntime | None,
    ) -> None:
        """Acquire references in plugin order, registering each before the next possible suspension."""
        for name, (entry, factory) in factories.items():
            if name not in selected:
                continue
            if retain is not None and name in retain._instances:
                retain.backend(name, plugins)
                instance = retain._instances[name]
                instance.acquire(self._stack)
            else:
                try:
                    instance = await self._open(entry, factory)
                except Exception:
                    msg = f"Could not activate memory backend plugin:{name}"
                    raise PluginValidationError(msg) from None
            self._instances[name] = instance

    async def retire(self) -> None:
        """Reject new operations synchronously, then drain releases in reverse order."""
        if not self.retired:
            self.retired = True
            await run_coroutine_until_complete(self._stack.aclose())


async def bind_memory(
    config: Config,
    plugins: ConfigPlugins,
    *,
    retain: MemoryRuntime | None = None,
) -> ConfigPlugins:
    """Bind storage to a serving copy, sharing code and optionally unchanged provider instances."""
    selected = set(memory_plugin_selectors(config).values())
    if not selected:
        if plugins.generation.memory is None:
            return plugins
        return replace(plugins, generation=replace(plugins.generation, memory=None))
    factories = plugins.memory_factories()
    validate_memory_plugins(config, factories)
    owner = MemoryRuntime(plugins)
    try:
        await owner.activate(selected, factories, plugins, retain)
        return replace(plugins, generation=replace(plugins.generation, memory=owner))
    except BaseException:
        await owner.retire()
        raise


async def retire_memory(generation: PluginGeneration) -> None:
    """Release this generation's references without waiting for borrowed instances."""
    if generation.memory is not None:
        await generation.memory.retire()
