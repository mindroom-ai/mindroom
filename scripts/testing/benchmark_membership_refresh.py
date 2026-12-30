"""Compare serial and four-way room membership refresh on fixed, offline workloads."""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import nio
from structlog import ReturnLogger

from mindroom import agent_reply_membership as membership
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.agent_reply_membership_sync import AgentReplyMembershipSync
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.matrix.state import matrix_state_for_runtime, update_matrix_state

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine, Sequence

    from mindroom.constants import RuntimePaths
    from mindroom.matrix.state import MatrixState

_DOMAIN = "benchmark.invalid"
_PRIMARY = f"@observer_a:{_DOMAIN}"
_SECONDARY = f"@observer_b:{_DOMAIN}"
_REQUESTER = f"@requester:{_DOMAIN}"
_BOUND = 4


@dataclass(frozen=True)
class _Case:
    name: str
    rooms: int
    invalidated: int = 0
    partial: bool = False
    server_limit: int | None = None
    close_observer: bool = False


_CASES = (
    _Case("cold_20", 20),
    _Case("cold_40", 40),
    _Case("mostly_ready", 24, invalidated=3),
    _Case("single_room_invalidated", 24, invalidated=1),
    _Case("partial_readiness", 6, partial=True),
    _Case("throttled", 8, server_limit=2),
    _Case("observer_closed", 6, invalidated=3, close_observer=True),
)


@dataclass(frozen=True)
class _Sample:
    outcome: membership.RefreshOutcome
    refresh_ms: float
    publication_ms: float | None
    requests: int
    peak_reads: int
    retries: int
    throttled: int
    ready_rooms: int
    unready_grant_keys: tuple[str, ...]


@dataclass
class _Transport:
    """The two fake accounts share one server capacity and one record of member requests."""

    request_seconds: float = 0
    server_limit: int | None = None
    failed_room: str | None = None
    racing_room: str | None = None
    release: asyncio.Event | None = None
    reading: asyncio.Event = field(default_factory=asyncio.Event)
    requests: Counter[tuple[str, str]] = field(default_factory=Counter)
    active: int = 0
    peak: int = 0
    throttled: int = 0

    async def read(self, observer: str, room_id: str) -> nio.JoinedMembersResponse | nio.JoinedMembersError:
        attempt = (observer, room_id)
        self.requests[attempt] += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        throttled = self.server_limit is not None and self.active > self.server_limit
        self.reading.set()
        try:
            if self.release is not None:
                await self.release.wait()
            await asyncio.sleep(self.request_seconds)
            if throttled:
                self.throttled += 1
                return nio.JoinedMembersError("synthetic throttle", status_code="M_LIMIT_EXCEEDED")
            if room_id == self.failed_room:
                return nio.JoinedMembersError("synthetic failed room")
            if room_id == self.racing_room and self.requests[attempt] == 1:
                msg = "room membership changed during lookup"
                raise nio.LocalProtocolError(msg)
            return nio.JoinedMembersResponse(members=[nio.RoomMember(_REQUESTER, None, None)], room_id=room_id)
        finally:
            self.active -= 1


@dataclass
class _Account:
    user_id: str
    room_ids: tuple[str, ...]
    transport: _Transport

    async def joined_rooms(self) -> nio.JoinedRoomsResponse:
        return nio.JoinedRoomsResponse(rooms=list(self.room_ids))

    async def joined_members(self, room_id: str) -> nio.JoinedMembersResponse | nio.JoinedMembersError:
        return await self.transport.read(self.user_id, room_id)


@dataclass(frozen=True)
class _RoomRead:
    observer: str
    room_key: str
    room_id: str


@asynccontextmanager
async def _schedule_reads(
    clients: Sequence[nio.AsyncClient],
    plan: list[_RoomRead] | None,
) -> AsyncIterator[list[_RoomRead]]:
    """Record real serial builder reads, or prefetch that plan at the first measured read."""
    authoritative_read = membership._authoritative_room_members
    clients_by_id = {client.user_id: client for client in clients}
    seen: list[_RoomRead] = []
    tasks: list[asyncio.Task[frozenset[str] | None]] = []
    slots = asyncio.Semaphore(_BOUND)

    async def fetch(request: _RoomRead) -> frozenset[str] | None:
        async with slots:  # Keep each room in its slot through the real reader's retries and backoff.
            return await authoritative_read(
                clients_by_id[request.observer],
                room_key=request.room_key,
                room_id=request.room_id,
            )

    async with asyncio.TaskGroup() as group:

        async def read(client: nio.AsyncClient, *, room_key: str, room_id: str) -> frozenset[str] | None:
            request = _RoomRead(client.user_id, room_key, room_id)
            position = len(seen)
            seen.append(request)
            if plan is None:
                return await authoritative_read(client, room_key=room_key, room_id=room_id)
            # Both arms must visit the same reads; if inputs or builder behavior diverge, do not report a match.
            assert position < len(plan), (request, plan)
            assert request == plan[position], (request, plan[position])
            if not tasks:
                tasks.extend(group.create_task(fetch(item)) for item in plan)
            return await tasks[position]

        with patch.object(membership, "_authoritative_room_members", read):
            yield seen
        if plan is not None:
            assert seen == plan, (seen, plan)


def _fixture(root: Path, count: int) -> tuple[Config, RuntimePaths, dict[str, str]]:
    paths = resolve_runtime_paths(
        config_path=root / "config.yaml",
        storage_path=root / "state",
        process_env={"MATRIX_HOMESERVER": f"https://{_DOMAIN}"},
    )
    rooms = {f"room-{i:03d}": f"!room-{i:03d}:{_DOMAIN}" for i in range(count)}
    rooms["room-000-mirror"] = rooms["room-000"]
    config = Config.model_validate(
        {
            "rooms": {key: {} for key in rooms},
            "router": {"access": {"current_room_members": False, "members_of_rooms": sorted(rooms)}},
        },
    )

    def seed(state: MatrixState) -> None:
        for key, room_id in rooms.items():
            state.add_room(key, room_id, f"#{key}:{_DOMAIN}", key)

    update_matrix_state(paths, seed)
    return config, paths, rooms


def _pick_observer(_room_id: str, joined_observers: Sequence[str]) -> str | None:
    return min(joined_observers, default=None)


async def _measure(
    refresh: Callable[[], Coroutine[None, None, membership.RefreshOutcome]],
    close_observer: Callable[[], None],
    index: AgentReplyMembershipIndex,
    transport: _Transport,
) -> tuple[membership.RefreshOutcome, float]:
    started = time.perf_counter()
    if (release := transport.release) is None:
        outcome = await refresh()
    else:
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            attempt = tasks.create_task(refresh())
            await transport.reading.wait()
            assert transport.active > 0
            assert not attempt.done()
            before_close = index.snapshot
            close_observer()
            closed_snapshot = index.snapshot
            release.set()
        outcome = attempt.result()
        assert closed_snapshot is not before_close
        assert outcome == "voided"
        assert index.snapshot is closed_snapshot
    elapsed = round((time.perf_counter() - started) * 1000, 3)
    return outcome, elapsed


async def _sample(
    case: _Case,
    config: Config,
    paths: RuntimePaths,
    rooms: dict[str, str],
    *,
    request_ms: float,
    plan: list[_RoomRead] | None = None,
) -> tuple[_Sample, list[_RoomRead]]:
    room_ids = tuple(dict.fromkeys(rooms.values()))
    index = AgentReplyMembershipIndex()
    sync = AgentReplyMembershipSync(index, lambda: ())
    warmup = _Transport()
    accounts = (_Account(_PRIMARY, room_ids[:-1], warmup), _Account(_SECONDARY, (room_ids[0], room_ids[-1]), warmup))
    for account in accounts:
        sync.observer_loop_started(config, account.user_id)
        sync.observer_frame_settled(account.user_id)

    def observers() -> tuple[list[nio.AsyncClient], Callable[[str, Sequence[str]], str | None], bool]:
        active = [cast("nio.AsyncClient", account) for account in accounts if sync.observer_is_open(account.user_id)]
        return active, _pick_observer, True

    async def refresh() -> membership.RefreshOutcome:
        return await index.refresh(config, paths, observers)

    def close_observer() -> None:
        sync.observer_closed(config, _PRIMARY, reason="benchmark_close")

    if case.invalidated:
        warm_outcome = await refresh()
        assert warm_outcome == "published"
        for room_id in room_ids[: case.invalidated]:
            invalidated = index.mark_room_unready(config, paths, room_id, observer_user_id=_PRIMARY, reason="benchmark")
            assert invalidated
    transport = _Transport(
        request_seconds=request_ms / 1000,
        server_limit=case.server_limit,
        failed_room=room_ids[0] if case.partial else None,
        racing_room=room_ids[1] if case.partial else None,
        release=asyncio.Event() if case.close_observer else None,
    )
    for account in accounts:
        account.transport = transport

    matrix_state_for_runtime(paths)  # Neither strategy pays to load the fixture file into the cache.
    async with _schedule_reads(observers()[0], plan) as reads:
        outcome, elapsed = await _measure(refresh, close_observer, index, transport)
    expected = Counter(
        (_SECONDARY if room_id == room_ids[-1] else _PRIMARY, room_id)
        for room_id in room_ids[: case.invalidated or None]
    )
    if case.partial:
        expected[_PRIMARY, room_ids[1]] += 1  # One real retry, not another read for the alias.
    assert transport.requests == expected, (case.name, transport.requests, expected)
    unready = tuple(key for key in sorted(rooms) if not index.is_allowed(_REQUESTER, (key,), config, paths))
    sample = _Sample(
        outcome=outcome,
        refresh_ms=elapsed,
        publication_ms=elapsed if outcome != "voided" else None,
        requests=transport.requests.total(),
        peak_reads=transport.peak,
        retries=transport.requests.total() - len(transport.requests),
        throttled=transport.throttled,
        ready_rooms=len(set(room_ids) - {rooms[key] for key in unready}),
        unready_grant_keys=unready,
    )
    return sample, reads


async def run_benchmark(root: Path, *, request_ms: float = 10) -> dict[str, dict[str, _Sample]]:
    """Run both strategies against the same inputs, with fresh index and transport state for each."""
    results = {}
    with patch.object(membership, "logger", ReturnLogger()):
        for case in _CASES:
            config, paths, rooms = _fixture(root / case.name, case.rooms)
            serial, plan = await _sample(case, config, paths, rooms, request_ms=request_ms)
            four_way, _ = await _sample(case, config, paths, rooms, request_ms=request_ms, plan=plan)
            results[case.name] = {"serial": serial, "four_way": four_way}
    return results


def main() -> None:
    """Print the fixed comparisons as JSON without accessing any external system."""
    with TemporaryDirectory(prefix="mindroom-membership-benchmark-") as root:
        results = asyncio.run(run_benchmark(Path(root)))
    report = {case: {mode: asdict(sample) for mode, sample in pair.items()} for case, pair in results.items()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
