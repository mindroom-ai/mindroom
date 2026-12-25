"""Shared host boundaries for runtime service lifecycle and binding."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Protocol

from mindroom.agents import ensure_default_agent_workspaces
from mindroom.knowledge.status import reconcile_knowledge_mode_transition_states

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["RuntimeBinder", "RuntimeService", "sync_workspaces"]


class RuntimeService(Protocol):
    """A long-running service that each config sync starts, reconfigures, or stops."""

    @property
    def name(self) -> str:
        """Return the name its shutdown step reports."""
        ...

    async def sync(self, config: Config) -> None:
        """Bring the service in line with ``config``."""
        ...

    async def stop(self) -> None:
        """Stop the service and wait until its work has ended."""
        ...


class RuntimeBinder(Protocol):
    """A capability bound to the current config and fleet, and withdrawn before replacement."""

    def bind_if_ready(self, config: Config, bots: Mapping[str, AgentBot]) -> None:
        """Publish the capability if its targets are ready."""
        ...

    def unbind(self) -> None:
        """Withdraw the capability before its targets change."""
        ...


async def sync_workspaces(config: Config, paths: RuntimePaths, previous_config: Config | None = None) -> None:
    """Prepare workspace defaults and reconcile knowledge settings before their services sync."""
    if previous_config is not None:
        await asyncio.to_thread(reconcile_knowledge_mode_transition_states, previous_config, config, paths)
    await asyncio.to_thread(ensure_default_agent_workspaces, config, paths)
