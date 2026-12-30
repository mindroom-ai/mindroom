"""The call transcript runtime: the service, the router it posts through, and the loop that checks its calls."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest

from mindroom.call_transcripts.access import CallRefusedError
from mindroom.call_transcripts.segments import SpeechResult
from mindroom.call_transcripts.service import CallTranscript, CallTranscriptService, TranscriptMessage
from mindroom.call_transcripts.store import CallTranscriptStore
from mindroom.config.calls import CallsConfig, CallTranscriptsConfig
from mindroom.config.main import Config
from mindroom.config.personal_agents import (
    PersonalAgentRoster,
    PersonalAgentRosterEntry,
    personal_agent_roster_path,
    read_personal_agent_roster,
)
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.embeddings.health_state import capture_embedder_health_recorder, publish_embedder_health_config
from mindroom.matrix.personal_room_store import (
    PERSONAL_ROOM_OWNERSHIP_EVENT,
    PersonalRoomAdoption,
    PersonalRoomRecord,
    personal_room_ownership,
    personal_room_record_path,
    read_personal_room,
    write_personal_room,
)
from mindroom.matrix_content_keys import CALL_TRANSCRIPT_CONTENT_KEY
from mindroom.orchestration.call_transcripts_runtime import CallTranscriptsRuntimeCoordinator
from mindroom.orchestration.config_updates import ConfigUpdatePlan
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.startup_errors import PermanentStartupError
from mindroom.voice.word_times import SpeechWord
from tests.call_transcripts.test_service import FakeAgentCall, FakeClock, FakeTranscriber, _wav
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.constants import RuntimePaths

ROOM = "!room:example.org"
OTHER_ROOM = "!other:example.org"
ANN = "@ann:example.org"


def _config(*, enabled: bool) -> Config:
    return Config(calls=CallsConfig(transcripts=CallTranscriptsConfig(enabled=enabled)))


def _router(
    *,
    running: bool = True,
    synced: bool = True,
    user_id: str = "@mindroom_router:example.org",
) -> MagicMock:
    """A bot, the owner account's unless named, answering no calls, whose client is in ``ROOM`` and finds Ann joined."""
    client = MagicMock(spec=nio.AsyncClient)
    client.user_id = user_id
    client.rooms = {ROOM: nio.MatrixRoom(ROOM, client.user_id)}

    async def state(room_id: str) -> nio.RoomGetStateResponse:
        joined = {"type": "m.room.member", "state_key": ANN, "sender": ANN, "content": {"membership": "join"}}
        return nio.RoomGetStateResponse(events=[joined], room_id=room_id)

    client.room_get_state.side_effect = state
    return MagicMock(client=client, running=running, first_sync_complete=synced, call_manager=None)


@dataclass
class _FakeCallManager:
    """An agent's call manager: the rooms it answers calls in, and its call in each room where it is in one."""

    rooms: set[str]
    calls: dict[str, FakeAgentCall] = field(default_factory=dict)

    def watches(self, room_id: str) -> bool:
        """Return whether the agent answers calls in the room."""
        return room_id in self.rooms

    def live_call(self, room_id: str) -> FakeAgentCall | None:
        """Return the agent's call in the room, None while it is in none there."""
        return self.calls.get(room_id)


def _calls_agent(manager: _FakeCallManager) -> MagicMock:
    """An agent bot answering calls, whose client is in ``ROOM`` and finds Ann joined to it."""
    bot = _router()
    bot.call_manager = manager
    return bot


class _Sleeps:
    """The loop's waits: recorded, each one only a turn of the event loop."""

    def __init__(self) -> None:
        self.delays: list[float] = []
        self._waited = asyncio.Event()

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)
        self._waited.set()
        await asyncio.sleep(0)

    async def until(self, condition: Callable[[], bool]) -> None:
        """Let the loop run, its store work in threads included, until ``condition`` holds; fail after 5 seconds."""
        async with asyncio.timeout(5):
            while not condition():
                self._waited.clear()
                await self._waited.wait()


def _coordinator(
    paths: RuntimePaths,
    config: Callable[[], Config],
    sleeps: _Sleeps,
    bots: Mapping[str, AgentBot] | None = None,
) -> CallTranscriptsRuntimeCoordinator:
    return CallTranscriptsRuntimeCoordinator(
        runtime_paths=paths,
        config_provider=config,
        bots=lambda: bots or {},
        sleep=sleeps,
    )


def _bots(router: MagicMock) -> dict[str, AgentBot]:
    return {ROUTER_AGENT_NAME: router}


def _bind(coordinator: CallTranscriptsRuntimeCoordinator, config: Config, bots: Mapping[str, AgentBot]) -> None:
    """Make ``bots`` the runtime's live bots and bind, as the orchestrator does once they run."""
    coordinator.bots = lambda: bots
    coordinator.bind_if_ready(config, bots)


async def _room_cannot_be_checked(service: CallTranscriptService) -> bool:
    """Return whether the service answers that the room cannot be checked, as it does without a ready router."""
    try:
        await service.live(ROOM, ANN)
    except CallRefusedError as refused:
        return refused.code == "unavailable"
    return False


# The service and the router


def test_there_is_no_service_while_call_transcripts_are_off(tmp_path: Path) -> None:
    """While off, the routes find no service, and no call database is made."""
    paths = test_runtime_paths(tmp_path)
    coordinator = _coordinator(paths, lambda: _config(enabled=False), _Sleeps())

    assert coordinator.service() is None
    assert not (paths.storage_root / "call_transcripts").exists()


def test_while_on_the_routes_always_reach_the_same_service(tmp_path: Path) -> None:
    """The service is made once it is on and kept, so what it holds in memory about live calls stays with it."""
    paths = test_runtime_paths(tmp_path)
    config = _config(enabled=True)
    coordinator = _coordinator(paths, lambda: config, _Sleeps())

    service = coordinator.service()

    assert isinstance(service, CallTranscriptService)
    assert coordinator.service() is service
    config = _config(enabled=False)
    assert coordinator.service() is None
    config = _config(enabled=True)
    assert coordinator.service() is service


@pytest.mark.asyncio
async def test_the_service_reads_rooms_through_the_router_only_while_it_is_bound_and_synced(tmp_path: Path) -> None:
    """Before binding, after unbinding, and before the router's first sync, the room cannot be checked."""
    paths = test_runtime_paths(tmp_path)
    config = _config(enabled=True)
    coordinator = _coordinator(paths, lambda: config, _Sleeps())
    service = coordinator.service()
    assert service is not None
    router = _router(synced=False)

    assert await _room_cannot_be_checked(service)

    _bind(coordinator, config, _bots(router))
    assert await _room_cannot_be_checked(service)

    router.first_sync_complete = True
    live = await service.live(ROOM, ANN)
    assert live.call is None

    router.running = False
    assert await _room_cannot_be_checked(service)

    router.running = True
    coordinator.unbind()
    assert await _room_cannot_be_checked(service)
    await coordinator.stop()


@pytest.mark.asyncio
async def test_a_calls_thread_is_titled_again_by_the_bound_router_only(tmp_path: Path) -> None:
    """The router titles the thread now, whatever its count, as after its own replies; unbound, nobody does."""
    config = _config(enabled=True)
    coordinator = _coordinator(test_runtime_paths(tmp_path), lambda: config, _Sleeps())
    service = coordinator.service()
    assert service is not None
    router = _router()
    transcript = CallTranscript(call_id="call1", room_id=ROOM, duration_seconds=60, turns=(), names={})
    message = TranscriptMessage(
        room_id=ROOM,
        call_id="call1",
        row_event_id="$row",
        body="We planned the launch.",
        transcript=transcript,
    )

    service._room.title_thread(message, "$notes")
    _bind(coordinator, config, _bots(router))
    service._room.title_thread(message, "$notes")
    coordinator.unbind()
    service._room.title_thread(message, "$notes")
    await coordinator.stop()

    router.post_response_effects.retitle_thread.assert_called_once_with(
        ROOM,
        "$row",
        event_id="$notes",
        body="We planned the launch.",
    )


@pytest.mark.asyncio
async def test_a_room_without_the_owner_account_is_read_and_posted_to_by_its_agent(tmp_path: Path) -> None:
    """With one person, one agent and no owner account in the room, the agent posts the row and titles its thread."""
    config = _config(enabled=True)
    coordinator = _coordinator(test_runtime_paths(tmp_path), lambda: config, _Sleeps())
    service = coordinator.service()
    assert service is not None
    agent = _router(user_id="@mindroom_code:example.org")
    elsewhere = _router()
    elsewhere.client.rooms = {}
    agent.client.room_send.return_value = nio.RoomSendResponse("$row", ROOM)
    _bind(coordinator, config, {ROUTER_AGENT_NAME: elsewhere, "code": agent})

    assert service._room.poster_joined(ROOM) is True
    assert (await service.live(ROOM, ANN)).call is None
    assert await service._room.post_row(ROOM, "call1") == "$row"
    service._room.retitle(ROOM, "$row", "$notes", "We planned the launch.")
    assert service._room.poster_joined("!nobody:example.org") is False
    await coordinator.stop()

    agent.client.room_send.assert_awaited_once()
    agent.post_response_effects.retitle_thread.assert_called_once()
    elsewhere.client.room_send.assert_not_awaited()
    elsewhere.client.room_get_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_bot_that_never_syncs_holds_back_only_the_rooms_no_synced_bot_is_in(tmp_path: Path) -> None:
    """A room whose steward and poster synced is read and posted to; a room without them is unknown, not empty."""
    config = _config(enabled=True)
    coordinator = _coordinator(test_runtime_paths(tmp_path), lambda: config, _Sleeps())
    service = coordinator.service()
    assert service is not None
    agent = _router(user_id="@mindroom_code:example.org")
    stuck = _router(synced=False)
    stuck.client.rooms = {}
    agent.client.room_send.return_value = nio.RoomSendResponse("$row", ROOM)
    _bind(coordinator, config, {ROUTER_AGENT_NAME: stuck, "code": agent})

    assert service._room.poster_joined(ROOM) is True
    assert (await service.live(ROOM, ANN)).call is None
    assert await service._room.post_row(ROOM, "call1") == "$row"
    assert service._room.poster_joined("!nobody:example.org") is None
    stuck.first_sync_complete = True
    assert service._room.poster_joined("!nobody:example.org") is False
    await coordinator.stop()


@pytest.mark.asyncio
async def test_binding_waits_for_a_running_bot_and_for_call_transcripts_to_be_on(tmp_path: Path) -> None:
    """Nothing binds without a running bot, or while off; a later bind replaces a stopped bot."""
    paths = test_runtime_paths(tmp_path)
    config = _config(enabled=True)
    coordinator = _coordinator(paths, lambda: config, _Sleeps())
    service = coordinator.service()
    assert service is not None

    _bind(coordinator, config, {})
    _bind(coordinator, config, _bots(_router(running=False)))
    _bind(coordinator, _config(enabled=False), _bots(_router()))
    assert await _room_cannot_be_checked(service)

    _bind(coordinator, config, _bots(_router()))
    assert (await service.live(ROOM, ANN)).call is None
    _bind(coordinator, _config(enabled=False), _bots(_router()))
    assert await _room_cannot_be_checked(service)
    await coordinator.stop()


@pytest.mark.asyncio
async def test_turning_call_transcripts_off_stops_the_writes_under_way_and_sends_no_more(tmp_path: Path) -> None:
    """Off, no write is sent from then on, and one under way is cancelled once the runtime rebinds, before any pass."""
    paths = test_runtime_paths(tmp_path)
    config = _config(enabled=True)

    async def no_next_pass(_seconds: float) -> None:
        await asyncio.Event().wait()

    coordinator = CallTranscriptsRuntimeCoordinator(
        runtime_paths=paths,
        config_provider=lambda: config,
        bots=dict,
        sleep=no_next_pass,
    )
    router = _router()
    sending = asyncio.Event()

    async def room_send(*_args: object, **_kwargs: object) -> nio.RoomSendResponse:
        """Never answer the first send; answer the others at once."""
        if not sending.is_set():
            sending.set()
            await asyncio.Event().wait()
        return nio.RoomSendResponse("$sent", ROOM)

    router.client.room_send.side_effect = room_send
    _bind(coordinator, config, _bots(router))
    service = coordinator.service()
    assert service is not None
    call = await service.join(ROOM, ANN)
    async with asyncio.timeout(5):
        await sending.wait()
    [write] = service._settling.values()

    config = _config(enabled=False)
    assert await service._room.post_row(ROOM, call.id) is None
    _bind(coordinator, config, _bots(router))
    await asyncio.wait([write], timeout=5)

    assert write.cancelled()
    assert router.client.room_send.await_count == 1
    await coordinator.stop()


# The loop


@pytest.mark.asyncio
async def test_the_loop_ticks_while_on_idles_while_off_and_reads_the_config_each_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each pass reads the settings: while off it waits 15 s without a tick; while on it waits what the tick asks."""
    paths = test_runtime_paths(tmp_path)
    ticks: list[float] = []

    async def tick(_service: CallTranscriptService) -> float:
        ticks.append(len(ticks))
        return 4.0

    monkeypatch.setattr(CallTranscriptService, "tick", tick)
    config = _config(enabled=True)
    sleeps = _Sleeps()
    coordinator = _coordinator(paths, lambda: config, sleeps)

    _bind(coordinator, config, _bots(_router()))
    await sleeps.until(lambda: len(ticks) >= 2)
    assert sleeps.delays[:2] == [4.0, 4.0]

    config = _config(enabled=False)
    ticked = len(ticks)
    waited = len(sleeps.delays)
    await sleeps.until(lambda: len(sleeps.delays) >= waited + 3)
    assert len(ticks) <= ticked + 1
    assert sleeps.delays[-2:] == [15.0, 15.0]

    config = _config(enabled=True)
    ticked = len(ticks)
    await sleeps.until(lambda: len(ticks) >= ticked + 2)
    await coordinator.stop()


@pytest.mark.asyncio
async def test_while_off_the_loop_holds_the_store_to_a_day_and_reads_and_writes_nothing_in_matrix(
    tmp_path: Path,
) -> None:
    """Off from the start, the loop still runs: a call not heard from for a day ends and its lines go, others stay."""
    paths = test_runtime_paths(tmp_path)
    config = _config(enabled=False)
    sleeps = _Sleeps()
    coordinator = _coordinator(paths, lambda: config, sleeps)
    router = _router()
    _bind(coordinator, config, _bots(router))
    await sleeps.until(lambda: len(sleeps.delays) >= 2)
    assert not (paths.storage_root / "call_transcripts").exists()

    store = CallTranscriptStore(paths.storage_root)
    calls: dict[str, tuple[str, float]] = {}
    for room_id, heard_at in ((ROOM, time.time() - 86_430), (OTHER_ROOM, time.time() - 30)):
        call, _ = store.ensure_live_call(room_id, at=heard_at)
        store.record_presence(call.id, ANN, at=heard_at)
        store.add_speech(call.id, user_id=ANN, said_at=heard_at, seconds=2.0, text="Hello there")
        calls[room_id] = (call.id, heard_at)
    waited = len(sleeps.delays)
    await sleeps.until(lambda: len(sleeps.delays) >= waited + 2)
    await coordinator.stop()

    lapsed_id, lapsed_at = calls[ROOM]
    lapsed = store.call(lapsed_id)
    assert lapsed is not None
    assert (lapsed.ended_at, lapsed.transcript_event_id) == (lapsed_at, None)
    assert lapsed.transcript_done_at is not None
    assert store.lines(lapsed_id) == []
    recent_id, _ = calls[OTHER_ROOM]
    recent = store.call(recent_id)
    assert recent is not None
    assert recent.ended_at is None
    assert len(store.lines(recent_id)) == 1
    assert router.client.mock_calls == []
    assert sleeps.delays[-2:] == [15.0, 15.0]


@pytest.mark.asyncio
async def test_off_and_back_on_between_two_passes_ends_nothing(tmp_path: Path) -> None:
    """Turned off and on again within one wait, the next pass goes on as if it had stayed on: every call keeps its lines."""
    paths = test_runtime_paths(tmp_path)
    config = _config(enabled=True)
    slept = asyncio.Event()
    woken = asyncio.Event()

    async def sleep(_seconds: float) -> None:
        slept.set()
        await woken.wait()
        woken.clear()

    coordinator = CallTranscriptsRuntimeCoordinator(
        runtime_paths=paths,
        config_provider=lambda: config,
        bots=dict,
        sleep=sleep,
    )
    store = CallTranscriptStore(paths.storage_root)

    def start_call(room_id: str) -> str:
        heard_at = time.time() - 5
        call, _ = store.ensure_live_call(room_id, at=heard_at)
        store.record_presence(call.id, ANN, at=heard_at)
        store.add_speech(call.id, user_id=ANN, said_at=heard_at, seconds=2.0, text="Hello there")
        return call.id

    before = start_call(ROOM)
    _bind(coordinator, config, {})
    async with asyncio.timeout(5):
        await slept.wait()

    config = _config(enabled=False)
    _bind(coordinator, config, {})
    config = _config(enabled=True)
    _bind(coordinator, config, {})
    after = start_call(OTHER_ROOM)
    slept.clear()
    woken.set()
    async with asyncio.timeout(5):
        await slept.wait()
    await coordinator.stop()

    for call_id in (before, after):
        stored = store.call(call_id)
        assert stored is not None
        assert stored.ended_at is None
        assert len(store.lines(call_id)) == 1


@pytest.mark.asyncio
async def test_a_failing_pass_never_stops_the_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pass that raises is logged; the loop waits 15 s and goes on."""
    paths = test_runtime_paths(tmp_path)
    ticks: list[int] = []

    async def tick(_service: CallTranscriptService) -> float:
        ticks.append(1)
        if len(ticks) == 1:
            msg = "A bug in a pass."
            raise RuntimeError(msg)
        return 2.0

    monkeypatch.setattr(CallTranscriptService, "tick", tick)
    config = _config(enabled=True)
    sleeps = _Sleeps()
    coordinator = _coordinator(paths, lambda: config, sleeps)

    _bind(coordinator, config, _bots(_router()))
    await sleeps.until(lambda: len(ticks) >= 3)

    assert sleeps.delays[:2] == [15.0, 2.0]
    await coordinator.stop()


@pytest.mark.asyncio
async def test_stopping_stops_the_service_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stop cancels the transcript messages the service is posting, once the loop that starts them has stopped."""
    paths = test_runtime_paths(tmp_path)
    config = _config(enabled=True)
    coordinator = _coordinator(paths, lambda: config, _Sleeps())
    service = coordinator.service()
    assert service is not None
    stopped: list[CallTranscriptService] = []

    async def stop(stopping: CallTranscriptService) -> None:
        stopped.append(stopping)

    monkeypatch.setattr(CallTranscriptService, "stop", stop)

    await coordinator.stop()

    assert stopped == [service]


@pytest.mark.asyncio
async def test_stopping_ends_the_loop_and_unbinds_the_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a stop no pass runs and the room cannot be checked."""
    paths = test_runtime_paths(tmp_path)
    ticks: list[int] = []

    async def tick(_service: CallTranscriptService) -> float:
        ticks.append(1)
        return 1.0

    monkeypatch.setattr(CallTranscriptService, "tick", tick)
    config = _config(enabled=True)
    sleeps = _Sleeps()
    coordinator = _coordinator(paths, lambda: config, sleeps)
    _bind(coordinator, config, _bots(_router()))
    await sleeps.until(lambda: len(ticks) >= 1)

    await coordinator.stop()
    stopped_at = len(ticks)
    for _ in range(20):
        await asyncio.sleep(0)

    assert len(ticks) == stopped_at
    service = coordinator.service()
    assert service is not None
    assert await _room_cannot_be_checked(service)


# Agent calls


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_a_rooms_agent_call_is_read_through_the_agent_answering_calls_there(
    tmp_path: Path,
    *,
    enabled: bool,
) -> None:
    """The agent in a call in the room reads it, without the router and whether call transcripts are on or off."""
    paths = test_runtime_paths(tmp_path)
    call = FakeAgentCall(spoken=((ANN, "Hello", 1_001.0),))
    bots: dict[str, AgentBot] = {
        ROUTER_AGENT_NAME: _router(running=False),
        "idle": _calls_agent(_FakeCallManager({ROOM, OTHER_ROOM})),
        "helper": _calls_agent(_FakeCallManager({ROOM}, {ROOM: call})),
    }
    coordinator = _coordinator(paths, lambda: _config(enabled=enabled), _Sleeps(), bots)

    in_call = coordinator.agent_call_room(ROOM)
    idle = coordinator.agent_call_room(OTHER_ROOM)

    assert in_call is not None
    assert in_call.call is call
    live = await in_call.live(ANN)
    assert live.call is not None
    assert (live.call.id, [line.text for line in live.lines]) == ("agentcall", ["Hello"])
    assert idle is not None
    assert idle.call is None
    assert coordinator.agent_call_room("!nobody:example.org") is None


@pytest.mark.asyncio
async def test_an_agent_call_cannot_be_read_while_its_agent_is_not_ready(tmp_path: Path) -> None:
    """Until the agent runs and has synced, nobody can be told whether they are in its room."""
    paths = test_runtime_paths(tmp_path)
    agent = _calls_agent(_FakeCallManager({ROOM}))
    coordinator = _coordinator(paths, lambda: _config(enabled=False), _Sleeps(), {"helper": agent})
    agent.first_sync_complete = False

    agent_room = coordinator.agent_call_room(ROOM)

    assert agent_room is not None
    with pytest.raises(CallRefusedError) as refused:
        await agent_room.live(ANN)
    assert refused.value.code == "unavailable"


@pytest.mark.asyncio
async def test_nobody_is_a_member_of_a_room_the_calls_agent_is_not_in(tmp_path: Path) -> None:
    """A room missing from the agent's own rooms is answered at once, without asking the homeserver for its state."""
    agent = _calls_agent(_FakeCallManager({ROOM, OTHER_ROOM}))
    paths = test_runtime_paths(tmp_path)
    coordinator = _coordinator(paths, lambda: _config(enabled=False), _Sleeps(), {"helper": agent})

    left = coordinator.agent_call_room(OTHER_ROOM)

    assert left is not None
    assert await left.room.is_member(OTHER_ROOM, ANN) is False
    assert await left.room.display_names(OTHER_ROOM, [ANN]) is None
    agent.client.room_get_state.assert_not_awaited()
    assert await left.room.is_member(ROOM, ANN) is True


# Wiring in the orchestrator


@pytest.mark.asyncio
@pytest.mark.parametrize("entities", [{ROUTER_AGENT_NAME, "general"}, {"general"}])
async def test_the_orchestrator_unbinds_call_transcripts_when_any_entity_changes(
    tmp_path: Path,
    entities: set[str],
) -> None:
    """Any bot may be a room's steward or poster, so calls stop reading and posting before any of them stops."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=test_runtime_paths(tmp_path), config=Config())

    with patch.object(orchestrator._call_transcripts_runtime, "unbind") as unbind:
        await orchestrator._entities_changing(entities)

    unbind.assert_called_once_with()


def test_the_orchestrator_binds_call_transcripts_with_the_other_router_runtimes(tmp_path: Path) -> None:
    """Call transcripts bind to the router wherever trigger delivery does, once the runtime runs."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=test_runtime_paths(tmp_path), config=Config())
    orchestrator.running = True

    with patch.object(orchestrator._call_transcripts_runtime, "bind_if_ready") as bind:
        orchestrator._bind_trigger_runtimes()

    bind.assert_called_once_with(orchestrator.config, orchestrator.agent_bots)


@pytest.mark.asyncio
async def test_the_orchestrator_stops_call_transcripts_on_shutdown(tmp_path: Path) -> None:
    """Shutdown stops the loop and unbinds the router."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=test_runtime_paths(tmp_path), config=Config())

    with patch.object(orchestrator._call_transcripts_runtime, "stop") as stop:
        await orchestrator.stop()

    stop.assert_awaited_once()


def test_the_api_reaches_the_running_service_through_what_the_runtime_lends_it(tmp_path: Path) -> None:
    """The dashboard API gets the service while call transcripts are on, and nothing while they are off."""
    paths = test_runtime_paths(tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=_config(enabled=False))
    lent = orchestrator.embedded_runtime()

    assert lent.call_transcripts() is None
    orchestrator.config = _config(enabled=True)
    service = lent.call_transcripts()
    assert isinstance(service, CallTranscriptService)
    assert lent.call_transcripts() is service


def test_the_api_finds_agent_calls_among_the_runtimes_current_bots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dashboard API reads the bots the runtime runs at each request, so a restarted agent's calls are found."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=test_runtime_paths(tmp_path), config=Config())
    lent = orchestrator.embedded_runtime()

    assert lent.agent_call_room(ROOM) is None
    monkeypatch.setattr(orchestrator.fleet, "bots", {"helper": _calls_agent(_FakeCallManager({ROOM}))})
    agent_room = lent.agent_call_room(ROOM)
    assert agent_room is not None
    assert agent_room.call is None


def _private_capture(
    tmp_path: Path,
    *,
    template: bool = False,
) -> tuple[RuntimePaths, Config, MagicMock, list[dict[str, object]]]:
    """Configure an existing private assistant DM with its authoritative record and fresh Matrix state."""
    paths = test_runtime_paths(tmp_path)
    data: dict[str, object] = {
        "calls": {"transcripts": {"enabled": True}},
        "models": {"default": {"provider": "openai", "id": "placeholder"}},
        "rooms": {"lobby": {}},
        "agents": {"assistant": {"display_name": "Assistant"}},
        "personal_rooms": {"agent": "assistant", "onboarding_rooms": ["lobby"]},
    }
    if template:
        entry = PersonalAgentRosterEntry(
            template="per_user",
            user_id=ANN,
            username="ann",
            agent_name="assistant",
            matrix_username=None,
            user_display_name="Ann",
            source_room_id=OTHER_ROOM,
        )
        roster_path = personal_agent_roster_path(paths)
        roster_path.parent.mkdir(parents=True, exist_ok=True)
        roster_path.write_text(PersonalAgentRoster(entries=[entry]).model_dump_json())
        data["agents"] = {}
        data["personal_agents"] = {"per_user": {"agent": {"display_name": "Assistant"}}}
        data["personal_rooms"] = {"agent": "per_user", "onboarding_rooms": ["lobby"]}
    config = validate_config_with_runtime(data, paths)
    record = PersonalRoomRecord(user_id=ANN, alias="#dm:example.org", source_room_id=OTHER_ROOM, room_id=ROOM)
    write_personal_room(personal_room_record_path(paths, "assistant", ANN), record)
    assistant = "@mindroom_assistant:example.org"
    agent = _router(user_id=assistant)
    agent.agent_name = "assistant"
    agent.runtime_paths = paths
    agent.client.room_get_visibility.return_value = nio.RoomGetVisibilityResponse(ROOM, "private")
    agent.client.room_send.return_value = nio.RoomSendResponse("$row", ROOM)

    def event(kind: str, content: dict[str, object], *, key: str = "") -> dict[str, object]:
        return {"type": kind, "state_key": key, "sender": assistant, "content": content}

    events = [
        event("m.room.create", {"room_version": "12"}),
        event(PERSONAL_ROOM_OWNERSHIP_EVENT, personal_room_ownership(ANN, assistant)),
        event("m.room.member", {"membership": "join"}, key=ANN),
        event("m.room.member", {"membership": "join"}, key=assistant),
        event("m.room.join_rules", {"join_rule": "invite"}),
        event("m.room.history_visibility", {"history_visibility": "invited"}),
        event("m.room.power_levels", {}),
    ]
    agent.client.room_get_state.side_effect = lambda room_id: nio.RoomGetStateResponse(
        events=list(events),
        room_id=room_id,
    )
    return paths, config, agent, events


@pytest.mark.asyncio
async def test_external_capture_can_start_in_a_personal_assistant_dm_without_an_owner_bot(tmp_path: Path) -> None:
    """No MatrixRTC configuration or owner in the DM is needed; the joined assistant posts the call."""
    paths, config, agent, events = _private_capture(tmp_path)
    coordinator = _coordinator(paths, lambda: config, _Sleeps())
    service = coordinator.service()
    assert service is not None
    _bind(coordinator, config, {"assistant": agent})
    try:
        assert await service.destination(ROOM, ANN) is True
        marker = events.pop(1)
        with pytest.raises(CallRefusedError, match="no longer your private"):
            await service.destination(ROOM, ANN)
        # The ownership record still governs this room when another bot is running in it instead.
        _bind(coordinator, config, {"other": agent})
        with pytest.raises(CallRefusedError, match="requires private consent"):
            await service.join(ROOM, ANN, source_kind="external")
        _bind(coordinator, config, {"assistant": agent})
        events.insert(1, marker)

        call = await service.join(ROOM, ANN, source_kind="external", personal_only=True)
        await asyncio.gather(*service._settling.values())
        live = (await service.live(ROOM, ANN)).call
        assert live is not None
        assert (live.row_event_id, live.source_kind, live.members) == ("$row", "external", (ANN,))
        assert agent.client.room_send.call_args.kwargs["content"]["body"] == "External call"

        # Only the second (private proof) read needs history visibility.
        events.append(next(event for event in events if event["type"] == "m.room.history_visibility"))
        with pytest.raises(CallRefusedError) as ambiguous:
            await service.heartbeat_external(ROOM, ANN, call.id)
        assert ambiguous.value.code == "unavailable"
        events.pop()
        assert (await service.heartbeat_external(ROOM, ANN, call.id)).id == call.id

        # Verify against current Matrix state, not the full state cached while posting the row.
        events.append(
            {
                "type": "m.room.member",
                "state_key": "@guest:example.org",
                "sender": agent.client.user_id,
                "content": {"membership": "invite"},
            },
        )
        with pytest.raises(CallRefusedError, match="no longer your private"):
            await service.destination(ROOM, ANN)
        with pytest.raises(CallRefusedError, match="no longer your private"):
            await service.heartbeat_external(ROOM, ANN, call.id)
        assert (await service.live(ROOM, ANN)).call is None
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
async def test_adopted_private_capture_distinguishes_shared_history_from_unavailable_state(tmp_path: Path) -> None:
    """An attested creator and joined history can prove privacy; unavailable state cannot disprove it."""
    paths, config, agent, events = _private_capture(tmp_path)
    path = personal_room_record_path(paths, "assistant", ANN)
    record = read_personal_room(path)
    assert record is not None
    record.adoption = PersonalRoomAdoption(
        creator_user_id=ANN,
        agent_user_id=agent.client.user_id,
        expected_history_visibility="joined",
    )
    write_personal_room(path, record)
    create = events[0]
    create["sender"] = ANN
    history = next(event for event in events if event["type"] == "m.room.history_visibility")
    history["content"] = {"history_visibility": "joined"}
    coordinator = _coordinator(paths, lambda: config, _Sleeps())
    _bind(coordinator, config, {"assistant": agent})
    try:
        service = coordinator.service()
        assert service is not None
        assert await service.destination(ROOM, ANN) is True
        call = await service.join(ROOM, ANN, source_kind="external", personal_only=True)
        await asyncio.gather(*service._settling.values())

        record.adoption.expected_history_visibility = "shared"
        write_personal_room(path, record)
        history["content"] = {"history_visibility": "shared"}
        # The steward still gets complete state; only the independent private proof is unavailable.
        for snapshot in (events[1:], [{**create, "sender": None}, *events[1:]], [*events, history]):
            with (
                patch(
                    "mindroom.api.verified_room_state.read_filtered_room_state",
                    return_value=nio.RoomGetStateResponse(snapshot, ROOM),
                ),
                pytest.raises(CallRefusedError) as unavailable,
            ):
                await service.heartbeat_external(ROOM, ANN, call.id)
            assert unavailable.value.code == "unavailable"

        store = CallTranscriptStore(paths.storage_root)
        assert (stored := store.call(call.id)) is not None
        assert not stored.privacy_revoked
        with pytest.raises(CallRefusedError) as refused:
            await service.destination(ROOM, ANN)
        assert refused.value.code == "forbidden"
        with pytest.raises(CallRefusedError) as revoked:
            await service.heartbeat_external(ROOM, ANN, call.id)
        assert revoked.value.code == "forbidden"
        assert (stored := store.call(call.id)) is not None
        assert stored.privacy_revoked
    finally:
        await coordinator.stop()


def _capture_runtime(
    paths: RuntimePaths,
    config: Config,
    bots: Mapping[str, AgentBot],
    clock: FakeClock,
) -> CallTranscriptsRuntimeCoordinator:
    runtime = CallTranscriptsRuntimeCoordinator(
        paths,
        lambda: config,
        lambda: bots,
        sleep=lambda _: asyncio.Event().wait(),
        clock=clock,
    )
    runtime.bind_if_ready(config, bots)
    return runtime


async def _stop_capture_with_speech(
    runtime: CallTranscriptsRuntimeCoordinator,
    clock: FakeClock,
    *,
    personal_only: bool = False,
) -> str:
    with patch("mindroom.orchestration.call_transcripts_runtime.SpeechTranscriber", return_value=FakeTranscriber()):
        try:
            service = runtime.service()
            assert service is not None
            call = await service.join(ROOM, ANN, source_kind="external", personal_only=personal_only)
            await asyncio.gather(*service._settling.values())
            clock.advance(3)
            assert await service.speech(call.id, ANN, audio=_wav(), started_at=call.started_at) is not None
            await service.leave(call.id, ANN)
            return call.id
        finally:
            await runtime.stop()


async def _settle_capture(service: CallTranscriptService) -> None:
    await service.tick()
    await asyncio.gather(*service._settling.values())


async def _end_timed_capture(service: CallTranscriptService, clock: FakeClock, *, personal_only: bool = False) -> str:
    """Leave a call with timed remote speech due to settle at the next tick."""
    call = await service.join(ROOM, ANN, source_kind="external", personal_only=personal_only)
    await asyncio.gather(*service._settling.values())
    clock.advance(5)
    result = SpeechResult("Hello!", words=(SpeechWord(0, 6, 0.16, 0.9),))
    with patch("mindroom.call_transcripts.transcriber.SpeechTranscriber.transcribe", return_value=result):
        assert await service.speech(call.id, ANN, audio=_wav(4), started_at=call.started_at, speaker_role="remote")
    await service.leave(call.id, ANN)
    await asyncio.gather(*service._settling.values())
    clock.advance(31)
    return call.id


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["unbound", "rebound", "enabled"])
async def test_suspended_external_join_cannot_acquire_new_audio_eligibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A join may finish admission, but audio needs the binding that was eligible before its first await."""
    paths, config, agent, _ = _private_capture(tmp_path)
    config.calls.transcripts.nemotron_model_dir = None if change == "enabled" else "/model"
    clock = FakeClock()
    runtime = _capture_runtime(paths, config, {"assistant": agent}, clock)
    runtime.config_provider = lambda: config
    service = runtime.service()
    assert service is not None
    waiting, release = asyncio.Event(), asyncio.Event()
    verify = service._external.verify

    async def verify_then_wait(room_id: str, user_id: str, *, personal_only: bool | None = None) -> str | None:
        assistant = await verify(room_id, user_id, personal_only=personal_only)
        waiting.set()
        await release.wait()
        return assistant

    # Pause after the actual Matrix checks, including the private consent check.
    monkeypatch.setattr(service._external, "verify", verify_then_wait)
    joining = asyncio.create_task(service.join(ROOM, ANN, source_kind="external", personal_only=True))
    try:
        async with asyncio.timeout(5):
            await waiting.wait()
            if change == "enabled":
                config = config.model_copy(deep=True)
                config.calls.transcripts.nemotron_model_dir = "/model"
                runtime.apply_published_config(config)
            else:
                runtime.unbind()
                if change == "rebound":
                    _bind(runtime, config, {"assistant": agent})
            release.set()
            call = await joining
        assert not service._remote_speech.collects(call.id, clock())
    finally:
        release.set()
        joining.cancel()
        await asyncio.gather(joining, return_exceptions=True)
        await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("lazy", [False, True], ids=["existing", "lazy"])
async def test_api_shutdown_fences_remote_speakers_without_unbinding_transcripts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    lazy: bool,
) -> None:
    """API drain drops optional media immediately but leaves ordinary external transcripts available."""
    paths, config, agent, _ = _private_capture(tmp_path)
    config.calls.transcripts.nemotron_model_dir = "/model"
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    orchestrator.running = True
    monkeypatch.setattr(orchestrator.fleet, "bots", {"assistant": agent})
    runtime = orchestrator._call_transcripts_runtime
    clock = FakeClock()
    runtime.clock = clock
    runtime.sleep = lambda _: asyncio.Event().wait()
    orchestrator._bind_trigger_runtimes()
    lent = orchestrator.embedded_runtime()

    try:
        call_id = None
        if not lazy:
            service = lent.call_transcripts()
            assert service is not None
            call_id = await _end_timed_capture(service, clock, personal_only=True)
            assert service._remote_speech.collects(call_id, clock())
        else:
            assert runtime._service is None

        orchestrator.begin_shutdown()
        assert orchestrator.running  # The API is still draining, before stop().
        service = lent.call_transcripts()
        assert service is not None
        assert service._remote_speech.lease is None

        with patch.object(runtime, "bind_if_ready", wraps=runtime.bind_if_ready) as bind:
            orchestrator._bind_trigger_runtimes()
        bind.assert_not_called()
        runtime.apply_published_config(config.model_copy(deep=True))
        assert service._remote_speech.lease is None

        if call_id is None:
            call_id = await _end_timed_capture(service, clock, personal_only=True)
        assert not service._remote_speech.collects(call_id, clock())
        agent.client.room_send.return_value = nio.RoomSendResponse("$sent", ROOM)
        with patch("mindroom.call_transcripts.diarization._run_worker", return_value=bytes([7] * 400)) as worker:
            await _settle_capture(service)
        worker.assert_not_awaited()
        _assert_capture_posted_once(CallTranscriptStore(paths.storage_root), call_id, agent)
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_publishing_an_embedder_reload_immediately_discards_remote_audio(tmp_path: Path) -> None:
    """The new config retires both remote audio and the previous embedder's health writer before any await."""
    paths, config, agent, _ = _private_capture(tmp_path)
    config.calls.transcripts.nemotron_model_dir = "/model"
    config.memory.backend = "none"
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    clock = FakeClock()
    runtime = orchestrator._call_transcripts_runtime
    runtime.clock = clock
    runtime.sleep = lambda _: asyncio.Event().wait()
    _bind(runtime, config, {"assistant": agent})

    try:
        service = runtime.service()
        assert service is not None
        call_id = await _end_timed_capture(service, clock, personal_only=True)
        _bind(runtime, config, {"assistant": agent})
        assert service._remote_speech.collects(call_id, clock())
        publish_embedder_health_config(config)
        previous_writer = capture_embedder_health_recorder(config)
        new_config = config.model_copy(deep=True)
        new_config.memory.embedder.config.model = "replacement-model"

        orchestrator._publish_config(ConfigUpdatePlan(new_config=new_config), None)

        assert orchestrator.config is new_config
        assert not service._remote_speech.collects(call_id, clock())
        assert not previous_writer.record("stale embedding failure")
    finally:
        await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["model-reload", "unavailable"])
async def test_private_recheck_after_diarization_distinguishes_reload_from_failure(tmp_path: Path, change: str) -> None:
    """Only a genuine private Matrix failure postpones settlement, not a model-only publication during the read."""
    paths, config, agent, _ = _private_capture(tmp_path)
    config.calls.transcripts.nemotron_model_dir = "/model"
    clock = FakeClock()
    runtime = _capture_runtime(paths, config, {"assistant": agent}, clock)
    runtime.config_provider = lambda: config
    checking, release = asyncio.Event(), asyncio.Event()
    reads = 0

    async def visibility(room_id: str) -> nio.RoomGetVisibilityResponse | nio.RoomGetVisibilityError:
        nonlocal reads
        reads += 1
        if reads == 2:  # Preflight has succeeded; hold the post-inference private check.
            checking.set()
            await release.wait()
            if change == "unavailable":
                return nio.RoomGetVisibilityError("unavailable")
        return nio.RoomGetVisibilityResponse(room_id, "private")

    try:
        service = runtime.service()
        assert service is not None
        call_id = await _end_timed_capture(service, clock, personal_only=True)
        agent.client.room_get_visibility.side_effect = visibility
        with patch("mindroom.call_transcripts.diarization._run_worker", return_value=bytes([7] * 400)) as worker:
            async with asyncio.timeout(5):
                await service.tick()
                await checking.wait()
                [settling] = service._settling.values()
                if change == "model-reload":
                    settings = config.calls.transcripts.model_copy(update={"nemotron_model_dir": None})
                    config = config.model_copy(update={"calls": CallsConfig(transcripts=settings)})
                    runtime.apply_published_config(config)
                release.set()
                await asyncio.wait([settling])
            worker.assert_awaited_once()
        store = CallTranscriptStore(paths.storage_root)
        pending = store.call(call_id)
        assert pending is not None
        assert pending.retry_at == (clock() + 60 if change == "unavailable" else None)
        assert pending.transcript_done_at is None
        if pending.retry_at is not None:
            clock.advance(pending.retry_at - clock())
        agent.client.room_send.return_value = nio.RoomSendResponse("$sent", ROOM)
        await _settle_capture(service)
        _assert_capture_posted_once(store, call_id, agent)
    finally:
        await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_dir", [None, "/model"])
async def test_temporary_unbind_does_not_restart_native_notes(tmp_path: Path, model_dir: str | None) -> None:
    """An unrelated bot restart does not abandon a paid notes request, with or without speaker estimates."""
    paths, clock = test_runtime_paths(tmp_path), FakeClock()
    config = Config.model_validate(
        {
            "models": {"notes": {"provider": "openai", "id": "notes-model"}},
            "calls": {"transcripts": {"enabled": True, "notes_model": "notes", "nemotron_model_dir": model_dir}},
        },
    )
    before, after = _router(), _router()
    before.client.room_send.return_value = nio.RoomSendResponse("$row", ROOM)
    after.client.room_send.return_value = nio.RoomSendResponse("$sent", ROOM)
    runtime = _capture_runtime(paths, config, _bots(before), clock)
    started, release = asyncio.Event(), asyncio.Event()

    async def write_notes(_transcript: CallTranscript) -> str:
        started.set()
        await release.wait()
        return "Meeting notes"

    try:
        service = runtime.service()
        assert service is not None
        call = await service.join(ROOM, ANN)
        await asyncio.gather(*service._settling.values())
        clock.advance(5)
        with patch(
            "mindroom.call_transcripts.transcriber.SpeechTranscriber.transcribe",
            return_value=SpeechResult("Hi"),
        ):
            assert await service.speech(call.id, ANN, audio=_wav(), started_at=call.started_at)
        await service.leave(call.id, ANN)
        clock.advance(31)
        with patch("mindroom.call_transcripts.notes.ModelNotesWriter.write_notes", side_effect=write_notes) as notes:
            async with asyncio.timeout(5):
                await service.tick()
                await started.wait()
                [settling] = service._settling.values()
                runtime.unbind()
                _bind(runtime, config, _bots(after))
                release.set()
                await asyncio.wait([settling])
                await _settle_capture(service)
            notes.assert_awaited_once()
        _assert_capture_posted_once(CallTranscriptStore(paths.storage_root), call.id, after)
    finally:
        await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["preflight", "worker", "recheck"])
async def test_unbinding_during_diarization_does_not_postpone_transcript(  # noqa: PLR0915
    tmp_path: Path,
    phase: str,
) -> None:
    """A bot restart stops the optional attempt and the next bound check posts plain speech without backoff."""
    paths, clock = test_runtime_paths(tmp_path), FakeClock()
    config = Config(calls=CallsConfig(transcripts=CallTranscriptsConfig(enabled=True, nemotron_model_dir="/model")))
    before, after = _router(), _router()
    user_id = before.client.user_id
    events = [
        {"type": "m.room.create", "state_key": "", "sender": user_id, "content": {"room_version": "11"}},
        *(
            {"type": "m.room.member", "state_key": member, "sender": member, "content": {"membership": "join"}}
            for member in (ANN, user_id)
        ),
    ]
    before.client.room_get_state.side_effect = after.client.room_get_state.side_effect = lambda room_id: (
        nio.RoomGetStateResponse(events=events, room_id=room_id)
    )
    before.client.room_send.return_value = nio.RoomSendResponse("$row", ROOM)
    after.client.room_send.return_value = nio.RoomSendResponse("$sent", ROOM)
    runtime = _capture_runtime(paths, config, _bots(before), clock)
    started, stopped = asyncio.Event(), asyncio.Event()

    async def wait_for_unbind() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def worker(*_args: object) -> bytes:
        if phase == "worker":
            await wait_for_unbind()
        return bytes([7] * 400)

    checks = 0

    async def room_state(room_id: str) -> nio.RoomGetStateResponse:
        nonlocal checks
        checks += 1
        if (phase, checks) in {("preflight", 1), ("recheck", 2)}:
            await wait_for_unbind()
        return nio.RoomGetStateResponse(events=events, room_id=room_id)

    try:
        service = runtime.service()
        assert service is not None
        call_id = await _end_timed_capture(service, clock)
        before.client.room_get_state.side_effect = room_state
        with patch("mindroom.call_transcripts.diarization._run_worker", side_effect=worker) as infer:
            async with asyncio.timeout(5):
                await service.tick()
                await started.wait()
                [settling] = service._settling.values()
                runtime.unbind()
                if phase != "worker":
                    _bind(runtime, config, _bots(after))  # Rebind before the old Matrix read unwinds.
                await asyncio.wait([settling])
            assert infer.await_count == (phase != "preflight")
        assert stopped.is_set()
        store = CallTranscriptStore(paths.storage_root)
        assert (pending := store.call(call_id)) is not None
        assert pending.retry_at is None
        assert pending.transcript_done_at is None

        if phase == "worker":
            _bind(runtime, config, _bots(after))
        await _settle_capture(service)
        _assert_capture_posted_once(store, call_id, after)
        after.client.room_get_state.assert_awaited()
        [transcript] = [
            send.kwargs["content"][CALL_TRANSCRIPT_CONTENT_KEY]
            for send in after.client.room_send.await_args_list
            if CALL_TRANSCRIPT_CONTENT_KEY in send.kwargs["content"]
        ]
        assert transcript["turns"] == [{"sender": ANN, "text": "Hello!", "speaker": "others", "offset_seconds": 0}]
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_stopped_private_capture_survives_partial_restart_until_assistant_rejoins(tmp_path: Path) -> None:
    """An already synced bot in another room does not establish that the assistant left the recording destination."""
    paths, config, agent, _ = _private_capture(tmp_path)
    clock = FakeClock()
    store = CallTranscriptStore(paths.storage_root)
    before = _capture_runtime(paths, config, {"assistant": agent}, clock)
    call_id = await _stop_capture_with_speech(before, clock, personal_only=True)
    clock.advance(31)
    other = _router()
    other.client.rooms = {OTHER_ROOM: nio.MatrixRoom(OTHER_ROOM, other.client.user_id)}
    agent.running = False
    agent.client.rooms.clear()
    after = _capture_runtime(paths, config, {"assistant": agent, "router": other}, clock)
    try:
        service = after.service()
        assert service is not None
        assert service._room.poster_joined(ROOM) is False
        await service.tick()
        pending = store.call(call_id)
        assert pending is not None
        assert pending.transcript_done_at is None
        assert [line.text for line in store.lines(call_id)] == ["Hello there"]
        other.client.room_send.assert_not_called()

        agent.client.rooms[ROOM] = nio.MatrixRoom(ROOM, agent.client.user_id)
        agent.running = True
        agent.client.room_send.return_value = nio.RoomSendResponse("$saved-transcript", ROOM)
        await _settle_capture(service)
        delivered = store.call(call_id)
        assert delivered is not None
        assert delivered.transcript_event_id == "$saved-transcript"
    finally:
        await after.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("template", "drift"),
    [
        (False, None),
        (True, None),
        (False, "audience"),
        (False, "router-joined"),
        (True, "roster"),
        (False, "assignment"),
    ],
    ids=["retained", "retained-template", "guest-invited", "router-joined", "owner-changed", "reassigned"],
)
async def test_stopped_private_capture_revalidates_without_onboarding(
    tmp_path: Path,
    *,
    template: bool,
    drift: str | None,
) -> None:
    """Turning off onboarding alone preserves an admitted recording, never a new admission or a changed audience."""
    paths, config, agent, events = _private_capture(tmp_path, template=template)
    bots = {"assistant": agent}
    clock = FakeClock()
    call_id = await _stop_capture_with_speech(_capture_runtime(paths, config, bots, clock), clock, personal_only=True)
    if drift == "assignment":
        assert config.personal_rooms is not None
        reassigned_settings = config.personal_rooms.model_copy(update={"agent": "other"})
        config = config.model_copy(update={"personal_rooms": reassigned_settings})
    else:
        config = config.model_copy(update={"personal_rooms": None})
    if drift == "audience":
        events.append(
            {
                "type": "m.room.member",
                "state_key": "@guest:example.org",
                "sender": agent.client.user_id,
                "content": {"membership": "invite"},
            },
        )
    elif drift == "router-joined":
        router = _router()
        bots[ROUTER_AGENT_NAME] = router
        router.client.room_get_state.side_effect = agent.client.room_get_state.side_effect
        events.append(
            {
                "type": "m.room.member",
                "state_key": router.client.user_id,
                "sender": router.client.user_id,
                "content": {"membership": "join"},
            },
        )
    elif drift == "roster":
        [entry] = read_personal_agent_roster(paths)
        reassigned = PersonalAgentRoster(entries=[entry.model_copy(update={"user_id": "@another:example.org"})])
        personal_agent_roster_path(paths).write_text(reassigned.model_dump_json())

    clock.advance(31)
    agent.client.room_send.return_value = nio.RoomSendResponse("$after-restart", ROOM)
    runtime = _capture_runtime(paths, config, bots, clock)
    try:
        service = runtime.service()
        assert service is not None
        if drift == "router-joined":
            assert service._room.poster(ROOM) is bots[ROUTER_AGENT_NAME].client
        if drift is None:
            with pytest.raises(CallRefusedError, match="no longer your private"):
                await service.join(ROOM, ANN, source_kind="external", personal_only=True)
        await _settle_capture(service)
        store = CallTranscriptStore(paths.storage_root)
        assert (stored := store.call(call_id)) is not None
        assert stored.privacy_revoked is (drift is not None)
        assert stored.transcript_event_id == ("$after-restart" if drift is None else None)
        if drift == "router-joined":
            bots.pop(ROUTER_AGENT_NAME).client.room_send.assert_not_called()
            events.pop()
            clock.advance(61)
            await _settle_capture(service)
            assert store.lines(call_id) == []
            assert (after_departure := store.call(call_id)) is not None
            assert after_departure.transcript_event_id is None
    finally:
        await runtime.stop()


async def _restart_shared_capture(
    paths: RuntimePaths,
    config: Config,
    clock: FakeClock,
    preferred_name: str,
    preferred: MagicMock,
    fallback: MagicMock,
    startup: str,
) -> CallTranscriptsRuntimeCoordinator:
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    orchestrator.fleet.add(preferred_name, preferred)
    orchestrator.fleet.add("reader", fallback)
    preferred.client.rooms.clear()
    if startup != "syncing":
        preferred.running = False
        preferred.start = AsyncMock(
            side_effect=PermanentStartupError("bad config") if startup == "disabled" else RuntimeError("busy"),
        )
        await orchestrator.fleet.try_start({preferred_name})
        assert orchestrator.fleet.is_disabled(preferred_name) is (startup == "disabled")
    runtime = orchestrator._call_transcripts_runtime
    runtime.clock = clock
    runtime.sleep = lambda _: asyncio.Event().wait()
    runtime.bind_if_ready(config, orchestrator.agent_bots)
    return runtime


def _assert_capture_posted_once(store: CallTranscriptStore, call_id: str, poster: MagicMock) -> None:
    assert (delivered := store.call(call_id)) is not None
    assert delivered.transcript_event_id == "$sent"
    assert (
        sum(CALL_TRANSCRIPT_CONTENT_KEY in send.kwargs["content"] for send in poster.client.room_send.await_args_list)
        == 1
    )


def _assert_capture_revoked_without_post(store: CallTranscriptStore, call_id: str, poster: MagicMock) -> None:
    revoked = store.call(call_id)
    assert revoked is not None
    assert revoked.privacy_revoked
    assert store.lines(call_id) == []
    poster.client.room_send.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lost_power", "fallback_power", "startup"),
    [
        (False, 0, "syncing"),
        (True, 0, "syncing"),
        (True, 50, "syncing"),
        (False, 50, "syncing"),
        (False, 50, "retryable"),
        (False, 50, "disabled"),
    ],
    ids=[
        "read-only-fallback",
        "power-loss-read-only-fallback",
        "power-loss-writable-fallback",
        "writable-fallback",
        "retryable",
        "disabled",
    ],
)
@pytest.mark.parametrize("has_router", [True, False], ids=["owner-precedence", "matrix-id-precedence"])
async def test_stopped_shared_capture_rechecks_preferred_poster_during_partial_restart(
    tmp_path: Path,
    *,
    lost_power: bool,
    fallback_power: int,
    startup: str,
    has_router: bool,
) -> None:
    """Verify the preferred poster's power after election settles, not the fallback's power during sync."""
    paths, config, clock = test_runtime_paths(tmp_path), _config(enabled=True), FakeClock()
    preferred_name = ROUTER_AGENT_NAME if has_router else "agent"
    preferred_id = "@mindroom_z:example.org" if has_router else "@mindroom_a:example.org"
    fallback_id = "@mindroom_reader:example.org"
    levels = {ANN: 50, preferred_id: 100, fallback_id: fallback_power}
    events = [
        {"type": kind, "state_key": key, "sender": preferred_id, "content": content}
        for kind, key, content in [
            ("m.room.create", "", {"room_version": "11"}),
            ("m.room.power_levels", "", {"events_default": 50, "users": levels}),
            *(("m.room.member", member, {"membership": "join"}) for member in levels),
        ]
    ]

    def bot(user_id: str, *, synced: bool = True) -> MagicMock:
        agent = _router(user_id=user_id, synced=synced)
        agent.agent_user.user_id = user_id
        agent.client.room_get_state.side_effect = lambda room_id: nio.RoomGetStateResponse(
            events=events,
            room_id=room_id,
        )
        agent.client.room_send.return_value = nio.RoomSendResponse("$sent", ROOM)
        return agent

    before = _capture_runtime(paths, config, {preferred_name: bot(preferred_id), "reader": bot(fallback_id)}, clock)
    call_id = await _stop_capture_with_speech(before, clock)
    if lost_power:
        levels[preferred_id] = 0
    clock.advance(31)
    preferred, fallback = bot(preferred_id, synced=False), bot(fallback_id)
    after = await _restart_shared_capture(paths, config, clock, preferred_name, preferred, fallback, startup)
    store = CallTranscriptStore(paths.storage_root)
    try:
        service = after.service()
        assert service is not None
        assert service._room.poster(ROOM) is fallback.client
        if fallback_power and startup != "disabled":
            with pytest.raises(CallRefusedError) as refusal:
                await service.join(ROOM, ANN, source_kind="external")
            assert refusal.value.code == "unavailable"
        await _settle_capture(service)
        if startup == "disabled":
            _assert_capture_posted_once(store, call_id, fallback)
            return
        pending = store.call(call_id)
        assert pending is not None
        fallback.client.room_send.assert_not_called()
        assert not pending.privacy_revoked
        assert [line.text for line in store.lines(call_id)] == ["Hello there"]
        assert pending.retry_at is not None
        clock.advance(pending.retry_at - clock())
        preferred.client.rooms[ROOM] = nio.MatrixRoom(ROOM, preferred_id)
        preferred.running = preferred.first_sync_complete = True
        assert service._room.poster(ROOM) is preferred.client
        await _settle_capture(service)
        fallback.client.room_send.assert_not_called()
        if lost_power:
            _assert_capture_revoked_without_post(store, call_id, preferred)
        else:
            _assert_capture_posted_once(store, call_id, preferred)
    finally:
        await after.stop()
