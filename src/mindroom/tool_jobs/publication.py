"""Each agent's live background jobs in each room, published as room state so clients can show and cancel them."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, cast

import nio

from mindroom.event_journal.tool_jobs import TERMINAL_STATUSES
from mindroom.logging_config import get_logger
from mindroom.matrix.event_types import BACKGROUND_JOBS_EVENT_TYPE
from mindroom.matrix.state_failures import StateFailure, state_failure
from mindroom.tool_jobs.runtime import is_scope_member_job, is_scope_owned_job

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from mindroom.matrix.identity import MatrixID
    from mindroom.tool_jobs.runtime import BackgroundJob, JobWaitingOn

__all__ = ["JobStatePublisher"]

logger = get_logger(__name__)
# Agents meet new rooms without limit, so once the set is full, rooms outside it warn on every refused write.
_MAX_REFUSED_ROOMS = 4096
_MAX_CONCURRENT_WRITES = 4
# Tuwunel counts the replaced state's content toward the 65,535-byte event limit, so two contents share it with the rest
# of the event. Allowing 10,240 bytes for that rest (the envelope reserve Tuwunel's admin responder uses for its own
# messages), each write lists jobs in under half of what remains; a typical job takes about 300 bytes.
_MAX_LISTED_BYTES = 27_000
# Most calls end within seconds, and each write is a state event clients keep, so a running job its call still waits for
# shows only once it has run this long; the worker's periodic pass lists it then. A job waiting on a person or a cancel,
# one its call left running in the background, and one already listed show at once.
_LISTED_AFTER = timedelta(seconds=5)
_EMPTY: dict[str, object] = {"jobs": [], "total": 0}


class _PublishingBot(Protocol):
    """The Matrix account that answers for the jobs it publishes."""

    @property
    def client(self) -> nio.AsyncClient | None: ...

    @property
    def matrix_id(self) -> MatrixID: ...


def _job_state(job: BackgroundJob, *, waiting_on: JobWaitingOn | None = None) -> dict[str, object]:
    # Room state is not encrypted, so it never carries arguments, progress or results. Besides job metadata, it carries
    # opaque IDs a client joins to a child's live frames, a reply's tool trace, or a workflow run.
    state: dict[str, object] = {
        "job_id": job.job_id,
        "thread_id": job.owner.resolved_thread_id,
        "kind": {"delegation": "subagent", "workflow": "workflow"}.get(job.kind, "tool"),
        "tool": job.tool_name,
        "status": job.status,
        "started_at": job.created_at,
    }
    if job.status == "awaiting_approval" and waiting_on is not None:
        state["waiting_on"] = waiting_on
    if job.is_service:
        state["service"] = True
    if job.kind == "delegation":
        child = job.adapter["child"]
        join_keys = {"subagent": child.get("subagent_id"), "run": child.get("delegation_id")}
    elif job.kind == "workflow":
        join_keys = {"workflow": job.adapter.get("workflow")}
    else:
        join_keys = {"tool_call_id": job.adapter.get("tool_call_id")}
    state.update({key: value for key, value in join_keys.items() if isinstance(value, str) and value})
    return state


def _jobs_state_content(
    jobs: Sequence[BackgroundJob],
    *,
    awaited: Collection[str] = frozenset(),
    listed_before: Collection[str] = frozenset(),
    waiting_on: Mapping[str, JobWaitingOn] = MappingProxyType({}),
) -> dict[str, object]:
    """List live jobs that fit, favoring approvals over other work over passive services, newest in each group first.

    Display the selected jobs oldest first and include the totals before truncation. A running job in ``awaited``,
    which a call still waits for, is left out until it has run ``_LISTED_AFTER``, unless it is in ``listed_before``.
    """
    started_before = datetime.now(UTC) - _LISTED_AFTER
    live = [
        job
        for job in jobs
        if job.status not in TERMINAL_STATUSES
        and not is_scope_owned_job(job)
        and (
            job.status != "running"
            or job.job_id not in awaited
            or job.job_id in listed_before
            or datetime.fromisoformat(job.created_at) <= started_before
        )
    ]
    content: dict[str, object] = {"jobs": [], "total": len(live)}
    if passive_total := sum(job.is_service and job.status != "awaiting_approval" for job in live):
        content["passive_total"] = passive_total

    # Use the wire encoding and count the wrapper (including the empty list) before adding rows and commas.
    size = len(nio.Api.to_json(content).encode())
    live.sort(
        key=lambda job: (
            2 if job.status == "awaiting_approval" else 0 if job.is_service else 1,
            job.created_at,
            job.job_id,
        ),
        reverse=True,
    )
    listed: list[tuple[BackgroundJob, dict[str, object]]] = []
    for job in live:
        state = _job_state(job, waiting_on=waiting_on.get(job.job_id))
        row_bytes = len(nio.Api.to_json(state).encode()) + (1 if listed else 0)
        if size + row_bytes > _MAX_LISTED_BYTES:
            break
        size += row_bytes
        listed.append((job, state))
    listed.sort(key=lambda item: (item[0].created_at, item[0].job_id))
    content["jobs"] = [state for _, state in listed]
    return content


@dataclass
class JobStatePublisher:
    """Write each agent's jobs state in each room whenever it changes."""

    # What each (agent, room) state holds after its last successful write.
    _published: dict[tuple[str, str], dict[str, object]] = field(default_factory=dict)
    # Each (agent, room) whose last published state is non-empty and must be cleared once its live jobs end.
    _non_empty: set[tuple[str, str]] = field(default_factory=set)
    # Each (agent, room) whose last write was refused, so the refusal warns once however often the jobs change.
    _refused: set[tuple[str, str]] = field(default_factory=set)

    async def publish(
        self,
        bots: Callable[[str], _PublishingBot | None],
        jobs: Sequence[BackgroundJob],
        *,
        awaited: Collection[str] = frozenset(),
        ended_rooms: Collection[tuple[str, str]] = (),
        waiting_on: Mapping[str, JobWaitingOn] = MappingProxyType({}),
    ) -> None:
        """Rewrite the state of every agent and room whose live jobs changed; a failed write is retried next time.

        ``jobs`` are live jobs (or all retained jobs for callers that do not pass ``ended_rooms``) and
        ``ended_rooms`` names every ``(agent, room_id)`` retaining terminal jobs so a new process clears state left by
        a restart.
        ``awaited`` names the jobs a call still waits for; ``waiting_on`` names the reasons jobs wait for people.
        """
        groups, ended = self._group_jobs(jobs, ended_rooms)
        pending = iter(groups.items())

        async def publish_rooms() -> None:
            for (agent, room_id), group in pending:
                pair = (agent, room_id)
                published = self._published.get(pair)
                listed = [] if published is None else cast("list[dict[str, object]]", published["jobs"])
                listed_before = {str(job["job_id"]) for job in listed}
                content = _jobs_state_content(
                    group,
                    awaited=awaited,
                    listed_before=listed_before,
                    waiting_on=waiting_on,
                )
                # Only rooms with retained ended jobs may have a stale listing from an earlier process.
                if published == content or (published is None and content == _EMPTY and pair not in ended):
                    continue
                await self._publish_room(pair, bots(agent), content)

        async with asyncio.TaskGroup() as tasks:
            for _ in range(min(len(groups), _MAX_CONCURRENT_WRITES)):
                tasks.create_task(publish_rooms())

    async def _publish_room(
        self,
        pair: tuple[str, str],
        bot: _PublishingBot | None,
        content: dict[str, object],
    ) -> None:
        agent, room_id = pair
        # A room the bot left can no longer show its jobs, and refuses its writes.
        if bot is None or bot.client is None or room_id not in bot.client.rooms:
            return
        try:
            response = await bot.client.room_put_state(
                room_id=room_id,
                event_type=BACKGROUND_JOBS_EVENT_TYPE,
                content=content,
                state_key=bot.matrix_id.full_id,
            )
        except Exception:
            logger.warning("Publishing background jobs state failed; retrying", room_id=room_id, exc_info=True)
            return
        if isinstance(response, nio.RoomPutStateResponse):
            self._record_published(pair, content)
            self._refused.discard(pair)
        elif isinstance(response, nio.RoomPutStateError) and (
            state_failure(response) is StateFailure.REFUSED
            or (response.status_code == "M_TOO_LARGE" and response.http_status in (None, 413))
        ):
            self._warn_refused(agent, room_id, response.status_code or f"HTTP {response.http_status}")
            self._record_published(pair, content)
        else:
            logger.warning("Background jobs state was refused; retrying", room_id=room_id, response=str(response))

    def _record_published(self, pair: tuple[str, str], content: dict[str, object]) -> None:
        self._published[pair] = content
        if content == _EMPTY:
            self._non_empty.discard(pair)
        else:
            self._non_empty.add(pair)

    def _group_jobs(
        self,
        jobs: Sequence[BackgroundJob],
        ended_rooms: Collection[tuple[str, str]],
    ) -> tuple[dict[tuple[str, str], list[BackgroundJob]], set[tuple[str, str]]]:
        ended = {pair for pair in ended_rooms if pair not in self._published}
        groups: dict[tuple[str, str], list[BackgroundJob]] = {pair: [] for pair in (*self._non_empty, *ended)}
        for job in jobs:
            if job.owner.room_id is None or is_scope_member_job(job):
                continue
            pair = (job.owner.recipient, job.owner.room_id)
            if job.status not in TERMINAL_STATUSES:
                groups.setdefault(pair, []).append(job)
            elif pair not in self._published:
                ended.add(pair)
                groups.setdefault(pair, [])
        return groups, ended

    def _warn_refused(self, agent: str, room_id: str, status_code: str) -> None:
        """Warn that the room refused the agent's state, unless it already refused the agent's last write."""
        if (agent, room_id) in self._refused:
            return
        if len(self._refused) < _MAX_REFUSED_ROOMS:
            self._refused.add((agent, room_id))
        logger.warning(
            "Background jobs state was refused in this room",
            agent=agent,
            room_id=room_id,
            status_code=status_code,
            event_type=BACKGROUND_JOBS_EVENT_TYPE,
        )
