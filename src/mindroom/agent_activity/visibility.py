"""Common room, agent, and Matrix redaction rules for audit reads."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mindroom.config.personal_agents import read_personal_agent_roster_file

from .classify import agent_scope

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.history_visibility import RoomHistory

    from .models import ActivityRecord, AgentActionDetail

__all__ = ["RedactionReader", "RoomVisibility", "agent_filter", "masked_actions"]

type _RoomMembership = Callable[[Iterable[str]], Awaitable[list[str]]]
type _HistoryReader = Callable[[str, str], Awaitable[RoomHistory | None]]
type RedactionReader = Callable[[Sequence[tuple[str, str]]], Awaitable[set[tuple[str, str]]]]
_ROOM_BATCH = 16
_ROOM_TIMEOUT_SECONDS = 20


def _live_owned_agents(config: Config, paths: RuntimePaths, requester: str) -> set[str]:
    try:
        roster = read_personal_agent_roster_file(paths)
    except (OSError, ValueError):
        return set()
    seen: set[str] = set()
    owners: set[str] = set()
    for entry in (*roster.entries, *roster.created):
        if entry.agent_name in seen:
            continue
        seen.add(entry.agent_name)
        if (
            not entry.pending
            and requester in entry.owners
            and requester in (config.generated_agent_owners(entry.agent_name) or ())
        ):
            owners.add(entry.agent_name)
    return owners


def agent_filter(config: Config, paths: RuntimePaths, requester: str) -> tuple[str, tuple[str, ...]]:
    """SQL prefilter against both recorded scope and live config/roster before any room probes."""
    owned = _live_owned_agents(config, paths, requester)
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
        (json.dumps(blocked), json.dumps(private), requester, json.dumps(sorted(owned)), json.dumps(sorted(owned))),
    )


@dataclass(slots=True)
class RoomVisibility:
    """Probe only candidate rooms, caching answers and denials for this request alone."""

    user_id: str
    live_rooms: frozenset[str]
    joined: _RoomMembership
    history: _HistoryReader | None
    _windows: dict[str, RoomHistory | None] = field(default_factory=dict, init=False)

    async def _history(self, room_id: str) -> RoomHistory | None:
        if self.history is None:
            return None
        try:
            async with asyncio.timeout(_ROOM_TIMEOUT_SECONDS):
                return await self.history(room_id, self.user_id)
        except Exception:
            return None

    async def verify(self, rooms: Iterable[str]) -> None:
        """Verify unseen live rooms; even an empty request checks that membership is available."""
        candidates = [room for room in dict.fromkeys(rooms) if room in self.live_rooms and room not in self._windows]
        if not candidates:
            await self.joined(())
        for start in range(0, len(candidates), _ROOM_BATCH):
            batch = candidates[start : start + _ROOM_BATCH]
            self._windows.update(dict.fromkeys(batch))
            try:
                async with asyncio.timeout(_ROOM_TIMEOUT_SECONDS):
                    joined = await self.joined(batch)
            except TimeoutError:
                continue
            histories = await asyncio.gather(*(self._history(room) for room in joined))
            self._windows.update(zip(joined, histories, strict=True))

    def allows(self, room_id: str | None, timestamp_ms: int) -> bool:
        """Require live membership and a resolved history window."""
        if room_id is None or (window := self._windows.get(room_id)) is None:
            return False
        floor = window.since()
        return floor is None or timestamp_ms >= floor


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
