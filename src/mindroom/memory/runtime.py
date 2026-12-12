"""Loop-local ownership of open memory providers, independent of plugin code publication."""

from __future__ import annotations

import asyncio
import inspect
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, get_args

from mindroom.background_tasks import run_coroutine_until_complete, wait_for_future_until_complete
from mindroom.config.resolution import memory_plugin_selectors
from mindroom.logging_config import get_logger
from mindroom.memory.contracts import (
    MemoryBackendUnavailableError,
    MemoryCapabilities,
    MemoryDeliveryAuthorizer,
    MemoryOperation,
    MemoryPolicyError,
)
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.plugins import config_plugins, validate_memory_plugins

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from mindroom.config.main import Config
    from mindroom.config.plugin import PluginEntryConfig
    from mindroom.constants import RuntimePaths
    from mindroom.memory.contracts import MemoryDeliveryAuthorizationContext, MemoryProvider
    from mindroom.tool_system.plugins import ConfigPlugins, MemoryFactory, PluginGeneration

__all__ = ["MemoryRuntime", "authorize_memory_delivery", "bind_memory", "retire_memory"]

logger = get_logger(__name__)


@dataclass(slots=True, repr=False)
class _Instance:
    plugin_name: str
    backend: MemoryProvider
    factory: MemoryFactory
    entry_state: tuple[str, bool, bool, object]
    references: int = 0

    def register(self, stack: AsyncExitStack) -> None:
        backend = self.backend
        if backend is None or isinstance(backend, type) or not inspect.iscoroutinefunction(backend.aclose):
            raise TypeError
        # Own a closable result before checking the rest of its contract.
        self.acquire(stack)
        if (
            not isinstance(backend.capabilities, MemoryCapabilities)
            or not isinstance(backend.context_label, str)
            or not all(inspect.iscoroutinefunction(getattr(backend, method)) for method in get_args(MemoryOperation))
        ):
            raise TypeError
        if backend.capabilities.requires_delivery_authorization and not (
            isinstance(backend, MemoryDeliveryAuthorizer) and inspect.iscoroutinefunction(backend.authorize_delivery)
        ):
            raise TypeError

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
                logger.warning(
                    "Memory provider close failed",
                    plugin=self.plugin_name,
                    error_type=type(result).__name__,
                )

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
        return self._bound_instance(name, plugins).backend

    def _bound_instance(self, name: str, plugins: ConfigPlugins) -> _Instance:
        instance = self._instance(name)
        if plugins.generation.memory is not self or plugins.runtime_paths != self.runtime_paths:
            raise MemoryBackendUnavailableError
        pair = plugins.memory_factories().get(name)
        if pair is None or pair[1] is not instance.factory or pair[0].reload_state() != instance.entry_state:
            raise MemoryBackendUnavailableError
        return instance

    @asynccontextmanager
    async def borrow(self, name: str) -> AsyncIterator[None]:
        """Keep a single provider alive through an operation, even across multiple retirements."""
        instance = self._instance(name)
        instance.references += 1
        try:
            yield
        finally:
            await instance.release()

    async def _open(self, name: str, entry: PluginEntryConfig, factory: MemoryFactory) -> _Instance:
        state = entry.reload_state()
        msg = f"Could not activate memory backend plugin:{name}"
        try:
            backend = await factory(entry.settings, self.runtime_paths)
        except PluginValidationError:
            raise PluginValidationError(msg) from None
        except Exception as exc:
            logger.warning("Memory provider activation failed", plugin=name, error_type=type(exc).__name__)
            error = MemoryBackendUnavailableError()
            error.args = (msg,)
            raise error from None

        instance = _Instance(name, backend, factory, state)
        try:
            instance.register(self._stack)
        except Exception as exc:
            logger.warning("Memory provider activation failed", plugin=name, error_type=type(exc).__name__)
            raise PluginValidationError(msg) from None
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
                instance = retain._bound_instance(name, plugins)
                instance.acquire(self._stack)
            else:
                instance = await self._open(name, entry, factory)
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
    selectors = memory_plugin_selectors(config)
    if not selectors:
        if plugins.generation.memory is None:
            return plugins
        return replace(plugins, generation=replace(plugins.generation, memory=None))
    factories = plugins.memory_factories()
    validate_memory_plugins(config, factories, selectors=selectors)
    owner = MemoryRuntime(plugins)
    try:
        await owner.activate(set(selectors.values()), factories, plugins, retain)
        return replace(plugins, generation=replace(plugins.generation, memory=owner))
    except BaseException:
        await owner.retire()
        raise


async def retire_memory(generation: PluginGeneration) -> None:
    """Release this generation's references without waiting for borrowed instances."""
    if generation.memory is not None:
        await generation.memory.retire()


async def authorize_memory_delivery(
    config: Config,
    runtime_paths: RuntimePaths,
    ctx: MemoryDeliveryAuthorizationContext,
    *,
    revalidate_delivery: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """Authorize with the current provider and revalidate delivery before accepting its decision."""
    view = config_plugins(config, runtime_paths)
    owner = view.generation.memory
    name = ctx.selector.removeprefix("plugin:")
    if not view.generation.primary_owned or owner is None or owner.stopping or not ctx.selector.startswith("plugin:"):
        raise MemoryBackendUnavailableError
    backend = owner.backend(name, view)
    if not backend.capabilities.requires_delivery_authorization or not isinstance(backend, MemoryDeliveryAuthorizer):
        raise MemoryBackendUnavailableError
    denied = False
    async with owner.borrow(name):
        try:
            result = await backend.authorize_delivery(ctx)
        except MemoryPolicyError:
            denied = True
        except Exception:
            raise MemoryBackendUnavailableError from None
        else:
            if result is not None:  # A wrong return type is not permission.
                raise MemoryBackendUnavailableError
    if revalidate_delivery is not None:
        await revalidate_delivery()
    # No suspension may separate this generation check from the caller's write fence.
    if owner.retired or owner.stopping or config_plugins(config, runtime_paths).generation is not view.generation:
        raise MemoryBackendUnavailableError
    if denied:
        raise MemoryPolicyError
