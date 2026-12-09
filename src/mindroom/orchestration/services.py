"""Shared host boundaries for runtime service lifecycle, binding, and room events."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config

__all__ = ["RoomEventObserver", "RuntimeBinder", "RuntimeService"]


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


class RoomEventObserver(Protocol):
    """Observe room joins, live state, and admitted timeline activity."""

    async def restore_joined_room(self, bot: AgentBot, room_id: str) -> None:
        """Restore room-scoped state now that a bot is joined."""
        ...

    async def on_thread_tag_state(self, room_id: str, source: Mapping[str, Any]) -> None:
        """Observe a live thread-tag state event."""
        ...

    def on_admitted_room_activity(self, room_id: str) -> None:
        """Observe durable room activity."""
        ...

    def on_live_timeline_event(self, room_id: str, source: Mapping[str, Any]) -> None:
        """Observe a newly admitted non-history cleartext timeline event."""
        ...
