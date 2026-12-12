"""Common room, agent, and Matrix redaction rules for audit reads."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mindroom.logging_config import get_logger

from .classify import agent_scope

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Sequence

    from mindroom.config.main import Config
    from mindroom.matrix.history_visibility import RoomHistory

    from .models import ActivityRecord, AgentActionDetail

__all__ = ["ROOM_PROBE_BATCH_SIZE", "RedactionReader", "RoomVisibility", "agent_filter", "masked_actions"]

type _RoomMembership = Callable[[Iterable[str]], Awaitable[list[str]]]
type _HistoryReader = Callable[[str, str], Awaitable[RoomHistory | None]]
type RedactionReader = Callable[[Sequence[tuple[str, str]]], Awaitable[set[tuple[str, str]]]]
logger = get_logger(__name__)
ROOM_PROBE_BATCH_SIZE = 16
_ROOM_TIMEOUT_SECONDS = 20


def agent_filter(
    config: Config,
    requester: str,
    live_owners: dict[str, list[str]],
) -> tuple[str, tuple[str, ...]]:
    """SQL prefilter against both recorded scope and live config/roster before any room probes."""
    owned = {
        name
        for name, owners in live_owners.items()
        if requester in owners and requester in (config.generated_agent_owners(name) or ())
    }
    owned_json = json.dumps(sorted(owned))
    blocked, private = [], []
    for name in (*config.agents, *config.teams):
        scope, personal = agent_scope(config, name)
        if not owned.issuperset(personal):
            blocked.append(name)
        if scope == "private":
            private.append(name)
    return (
        """agent_name NOT IN (SELECT value FROM json_each(?))
        AND ((agent_scope != 'private' AND agent_name NOT IN (SELECT value FROM json_each(?))) OR requester_user_id = ?)
        AND (agent_scope != 'personal' OR json_array_length(personal_agents_json) > 0
             OR agent_name IN (SELECT value FROM json_each(?)))
        AND NOT EXISTS (
            SELECT 1 FROM json_each(personal_agents_json) WHERE value NOT IN (SELECT value FROM json_each(?)))""",
        (json.dumps(blocked), json.dumps(private), requester, owned_json, owned_json),
    )


@dataclass(slots=True)
class RoomVisibility:
    """Probe only candidate rooms, caching answers and denials for this request alone."""

    user_id: str
    live_rooms: frozenset[str]
    joined: _RoomMembership
    history: _HistoryReader | None
    _checked: bool = field(default=False, init=False)
    _windows: dict[str, RoomHistory | None] = field(default_factory=dict, init=False)

    async def _history(self, room_id: str) -> RoomHistory | None:
        if self.history is None:
            return None
        try:
            async with asyncio.timeout(_ROOM_TIMEOUT_SECONDS):
                return await self.history(room_id, self.user_id)
        except Exception as exc:
            logger.debug("agent_activity_room_history_failed", room_id=room_id, error_type=type(exc).__name__)
            return None

    async def verify(self, rooms: Iterable[str]) -> None:
        """Verify unseen live rooms; even an empty request checks that membership is available."""
        candidates = [room for room in dict.fromkeys(rooms) if room in self.live_rooms and room not in self._windows]
        if not candidates and not self._checked:
            await self.joined(())
            self._checked = True
        for start in range(0, len(candidates), ROOM_PROBE_BATCH_SIZE):
            batch = candidates[start : start + ROOM_PROBE_BATCH_SIZE]
            self._windows.update(dict.fromkeys(batch))
            try:
                async with asyncio.timeout(_ROOM_TIMEOUT_SECONDS):
                    joined = await self.joined(batch)
            except TimeoutError:
                logger.debug("agent_activity_room_membership_timed_out", room_count=len(batch))
                continue
            self._checked = True
            histories = await asyncio.gather(*(self._history(room) for room in joined))
            self._windows.update(zip(joined, histories, strict=True))

    def allows(self, room_id: str | None, timestamp_ms: int) -> bool:
        """Require live membership and a resolved history window."""
        window = None if room_id is None else self._windows.get(room_id)
        return window is not None and window.allows_timestamp(timestamp_ms)


def _refs(record: ActivityRecord) -> set[tuple[str, str]]:
    action = record.detail
    if not action.room_id:
        return set()
    return {(action.room_id, event) for event in (action.event_id, action.thread_id) if event}


async def masked_actions(
    records: Sequence[ActivityRecord],
    read_redactions: RedactionReader | None,
) -> list[tuple[AgentActionDetail, bool]]:
    """Look up cited events together; withhold their content if the lookup is unavailable."""
    refs = [_refs(record) for record in records]
    keys = set().union(*refs)
    redacted = keys
    if keys and read_redactions is not None:
        with suppress(Exception):  # Default to masking every reference if the journal is unavailable.
            redacted = await read_redactions(sorted(keys))
    return [
        (
            record.detail.model_copy(
                update={
                    "summary": "[redacted]",
                    "redacted_args_preview": None,
                    "redacted_result_preview": None,
                    "redacted_error_preview": None,
                },
            ),
            True,
        )
        if keys_for_action & redacted
        else (record.detail, False)
        for record, keys_for_action in zip(records, refs, strict=True)
    ]
