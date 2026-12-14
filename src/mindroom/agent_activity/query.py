"""Filter and page the index without retaining transactions across visibility checks."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import string
from contextlib import aclosing
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from itertools import batched
from typing import TYPE_CHECKING

from .models import RETENTION_MS, AgentAction, AgentActionListResponse, now_ms
from .visibility import ROOM_PROBE_BATCH_SIZE, masked_actions

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from .models import ActionCategory, ActionStatus, ActivityRecord, AgentActionDetail
    from .store import ActivityStore
    from .visibility import RedactionReader, RoomVisibility

__all__ = ["ActionFilters", "ActivityQuery", "InvalidActivityQueryError"]

_KEY_FORMAT = re.compile(r"[a-z]{2}:[0-9a-f]{64}")
_CURSOR_FORMAT = re.compile(r"[a-zA-Z0-9_-]{1,256}")
_SCAN_BATCH = 128
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MILLISECOND = timedelta(milliseconds=1)
_SQLITE_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
type _Position = tuple[int, str]


class InvalidActivityQueryError(ValueError):
    """An invalid date range or a cursor that cannot resume this query."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class ActionFilters:
    """Normalized list filters, excluding the page size and moving retention floor."""

    room_id: str | None = None
    agent_name: str | None = None
    category: ActionCategory | None = None
    status: ActionStatus | None = None
    since: datetime | None = None
    until: datetime | None = None
    q: str | None = None

    def _clauses(self) -> tuple[str | None, list[object], str]:
        """Build the bound SQL filters (None if empty) and hash the logical query."""
        # The integer ceiling is the negation of the floor of the reversed delta.
        since = None if self.since is None else -((_EPOCH - self.since) // _MILLISECOND)
        until = None if self.until is None else (self.until - _EPOCH) // _MILLISECOND
        if self.since is not None and self.until is not None and self.since > self.until:
            msg = "since must not be later than until"
            raise InvalidActivityQueryError(msg, status_code=422)
        if self.q is not None and "\x00" in self.q:
            msg = "Search query cannot contain NUL characters"
            raise InvalidActivityQueryError(msg, status_code=422)
        fields = {
            "room_id": self.room_id,
            "agent_name": self.agent_name,
            "category": self.category,
            "status": self.status,
        }
        digest = hashlib.sha256(json.dumps([fields, since, until, self.q or None]).encode()).hexdigest()[:24]
        floor = now_ms() - RETENTION_MS
        if until is not None and (until < floor or (since is not None and since > until)):
            return None, [], digest
        clauses = ["timestamp_ms >= ?"]
        params: list[object] = [floor if since is None else max(floor, since)]
        for field, value in fields.items():
            if value is not None:
                clauses.append(f"{field} = ?")
                params.append(value)
        if until is not None:
            clauses.append("timestamp_ms <= ?")
            params.append(until)
        if self.q:
            escaped = self.q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            columns = ("agent_name", "tool_name", "summary", "redacted_args_preview")
            clauses.append("(" + " OR ".join(f"{name} LIKE ? ESCAPE '\\'" for name in columns) + ")")
            params.extend([f"%{escaped}%"] * len(columns))
        return " AND ".join(clauses), params, digest


def _encode_cursor(record: ActivityRecord, digest: str) -> str:
    timestamp, key = _position(record)
    data = json.dumps({"v": 1, "ts_ms": timestamp, "id": key, "fh": digest}, separators=(",", ":"))
    return base64.urlsafe_b64encode(data.encode()).decode().rstrip("=")


def _decode_cursor(cursor: str, digest: str) -> _Position:
    try:
        if _CURSOR_FORMAT.fullmatch(cursor):
            data = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
            if (
                isinstance(data, dict)
                and data.keys() == {"v", "ts_ms", "id", "fh"}
                and type(data["v"]) is int
                and data["v"] == 1
                and data["fh"] == digest
                and type(ts := data["ts_ms"]) is int
                and 0 <= ts < 2**63
                and isinstance(key := data["id"], str)
                and _KEY_FORMAT.fullmatch(key)
            ):
                return ts, key
    except (ValueError, RecursionError):
        pass
    msg = "Invalid activity cursor for these filters"
    raise InvalidActivityQueryError(msg)


def _position(record: ActivityRecord) -> _Position:
    return record.timestamp_ms, record.detail.action_id


def _matches_names(action: AgentActionDetail, q: str) -> bool:
    # SQLite's default LIKE folds only ASCII letters. Do the same for the still-visible fields of a masked row.
    folded = q.translate(_SQLITE_LOWER)
    return any(folded in name.translate(_SQLITE_LOWER) for name in (action.agent_name, action.tool_name or ""))


@dataclass(frozen=True, slots=True)
class ActivityQuery:
    """One authorized reader, with the same ownership and room checks for both operations."""

    store: ActivityStore
    ownership: tuple[str, tuple[str, ...]]
    rooms: RoomVisibility
    redactions: RedactionReader | None

    def _scope_sql(self) -> tuple[str, tuple[str, ...]]:
        ownership, params = self.ownership
        return f"room_id != '' AND room_id IN (SELECT value FROM json_each(?)) AND ({ownership})", (  # noqa: S608 - fixed internal ownership predicates
            json.dumps(sorted(self.rooms.live_rooms)),
            *params,
        )

    async def detail(self, action_id: str) -> AgentActionDetail | None:
        """Return no distinction between an absent row and an authorization denial."""
        await self.rooms.verify(())
        scope, params = self._scope_sql()
        rows = await self.store.read(f"action_id = ? AND {scope}", (action_id, *params), 1)
        if not rows or not (room_id := rows[0].detail.room_id):
            return None
        await self.rooms.verify((room_id,))
        if not self.rooms.allows(room_id, rows[0].timestamp_ms):
            return None
        [(action, _)] = await masked_actions(rows, self.redactions)
        return action

    async def page(self, filters: ActionFilters, limit: int, cursor: str | None) -> AgentActionListResponse:
        """Scan keyset chunks until there is one more authorized item than the page can hold."""
        limit = max(1, min(100, limit))
        clauses, params, digest = filters._clauses()
        after = None if cursor is None else _decode_cursor(cursor, digest)
        room = filters.room_id
        await self.rooms.verify(() if room is None else (room,))
        if clauses is None or (room is not None and not self.rooms.allows(room, now_ms())):
            return AgentActionListResponse(items=[], next_cursor=None, has_more=False)
        scope, scope_params = self._scope_sql()
        kept: list[ActivityRecord] = []
        rows = self._visible_rows(f"{scope} AND {clauses}", (*scope_params, *params), after)
        wanted = limit + 1
        async with aclosing(rows):
            while len(kept) <= limit:
                batch = []
                async for row in rows:
                    batch.append(row)
                    if len(batch) == wanted:
                        break
                if not batch:
                    break
                if not filters.q:
                    kept.extend(batch)
                    break
                # One page-level lookup; refill in bounded chunks if redaction invalidated text-only matches.
                for record, (action, masked) in zip(batch, await masked_actions(batch, self.redactions), strict=True):
                    if not masked or _matches_names(action, filters.q):
                        kept.append(replace(record, detail=action) if masked else record)
                wanted = _SCAN_BATCH
        page = kept[:limit]
        actions = (
            [record.detail for record in page]
            if filters.q
            else [action for action, _ in await masked_actions(page, self.redactions)]
        )
        has_more = len(kept) > limit
        return AgentActionListResponse(
            items=[AgentAction.model_validate(action.model_dump()) for action in actions],
            next_cursor=_encode_cursor(kept[limit - 1], digest) if has_more else None,
            has_more=has_more,
        )

    async def _visible_rows(
        self,
        where: str,
        params: tuple[object, ...],
        after: _Position | None,
    ) -> AsyncGenerator[ActivityRecord]:
        while True:
            rows = await self.store.read(
                where if after is None else f"{where} AND (timestamp_ms, action_id) < (?, ?)",
                params if after is None else (*params, *after),
                _SCAN_BATCH,
            )
            for batch in batched(rows, ROOM_PROBE_BATCH_SIZE, strict=False):
                await self.rooms.verify(row.detail.room_id for row in batch if row.detail.room_id)
                for row in batch:
                    if self.rooms.allows(row.detail.room_id, row.timestamp_ms):
                        yield row
            if len(rows) < _SCAN_BATCH:
                return
            after = _position(rows[-1])
