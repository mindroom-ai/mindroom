"""Call transcripts in the runtime: the service, the bots it reads and posts through, its loop, and agent calls."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from fastapi import HTTPException

from mindroom.api.verified_room_state import verify_private_personal_destination
from mindroom.background_tasks import SupervisedLoop
from mindroom.call_transcripts.access import CallRefusedError
from mindroom.call_transcripts.call_room import CallRoom
from mindroom.call_transcripts.notes import ModelNotesWriter
from mindroom.call_transcripts.service import AgentCallRoom, CallTranscriptService
from mindroom.call_transcripts.store import CallTranscriptStore, database_path
from mindroom.call_transcripts.transcriber import SpeechTranscriber
from mindroom.logging_config import get_logger
from mindroom.matrix.personal_room_store import is_personal_room
from mindroom.room_steward import joined_bot, pending_higher_priority_posters, room_poster, room_steward

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    import nio

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["CallTranscriptsRuntimeCoordinator"]

logger = get_logger(__name__)

# How long the loop waits while call transcripts are off, and after a pass that failed.
_IDLE_SECONDS = 15.0


@dataclass
class CallTranscriptsRuntimeCoordinator:
    """Own the call transcript service, lend it each room's steward and poster, and run the loop checking its calls.

    Also find the agent call to read live in a room, through the agent answering calls there.
    """

    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config]
    bots: Callable[[], Mapping[str, AgentBot]]
    """The runtime's current bots, whose agents' calls are read live."""
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    clock: Callable[[], float] = time.time
    """Wall-clock time, which calls are kept by."""
    entity_is_disabled: Callable[[str], bool] = lambda _: False
    shutdown_pending: Callable[[], bool] = lambda: False
    _bound: bool = field(default=False, init=False)
    _service: CallTranscriptService | None = field(default=None, init=False)
    _agent_rooms: dict[str, CallRoom] = field(default_factory=dict, init=False)
    """Each agent's view of the rooms it answers calls in, kept so polls share its reads of a room."""
    _loop: SupervisedLoop = field(init=False)

    def __post_init__(self) -> None:
        """Create the loop, which starts once the runtime first binds its bots, whether call transcripts are on or off."""
        self._loop = SupervisedLoop("call_transcripts", self._run)

    def bind_if_ready(self, config: Config, bots: Mapping[str, AgentBot]) -> None:
        """Start the loop, and read and post through the running bots while call transcripts are on."""
        self._bound = config.calls.transcripts.enabled and any(bot.running for bot in bots.values())
        self.apply_published_config(config)
        self._loop.start()

    def apply_published_config(self, config: Config) -> None:
        """Invalidate retained media and stop disabled writes as soon as the new config is published."""
        if self._service is not None:
            if config.calls.transcripts.enabled:
                self._service.configure_remote_speakers(config if self._bound and not self.shutdown_pending() else None)
            else:
                # Writes under way stop now, and none is sent while call transcripts are off.
                self._service.cancel_writes()

    def unbind(self) -> None:
        """Stop reading and posting through the bots, before any stops or is replaced; calls wait for the next bind."""
        self._bound = False
        self.retire_remote_speakers()

    def retire_remote_speakers(self) -> None:
        """Stop optional speaker work without withdrawing ordinary Matrix settlement during API drain."""
        if self._service is not None:
            self._service.configure_remote_speakers(None)

    async def stop(self) -> None:
        """Unbind the bots, stop the loop and the service, cancelling a pass and the messages being posted.

        No row or message they sent is posted twice.
        """
        self.unbind()
        await self._loop.stop()
        if self._service is not None:
            await self._service.stop()

    def service(self) -> CallTranscriptService | None:
        """Return the service while call transcripts are on, the same one each time; None while they are off."""
        if not self.config_provider().calls.transcripts.enabled:
            return None
        return self._made_service()

    def agent_call_room(self, room_id: str) -> AgentCallRoom | None:
        """Return the room as the agent answering calls in it reads it, with that agent's call there while it is in one.

        None when no agent answers calls in the room. This holds whether call transcripts are on or off.
        """
        watching: str | None = None
        for agent_name, bot in self.bots().items():
            manager = bot.call_manager
            if manager is None:
                continue
            if (call := manager.live_call(room_id)) is not None:
                return AgentCallRoom(room_id=room_id, room=self._agent_room(agent_name), call=call)
            if watching is None and manager.watches(room_id):
                watching = agent_name
        return None if watching is None else AgentCallRoom(room_id=room_id, room=self._agent_room(watching), call=None)

    def _agent_room(self, agent_name: str) -> CallRoom:
        room = self._agent_rooms.get(agent_name)
        if room is None:

            def reader(room_id: str) -> nio.AsyncClient | None:
                """Return the agent's client for a room it is in: nobody is a member of a room it left."""
                client = _synced_client(self.bots().get(agent_name))
                return client if client is not None and room_id in client.rooms else None

            # Only who is in the room and their names are read through it; an agent's view never posts or retitles.
            room = CallRoom(
                ready=lambda _room_id: _synced_client(self.bots().get(agent_name)) is not None,
                reader=reader,
                poster=lambda _room_id: None,
                retitle=lambda *_: None,
            )
            self._agent_rooms[agent_name] = room
        return room

    def _made_service(self) -> CallTranscriptService:
        if self._service is None:
            self._service = CallTranscriptService(
                CallTranscriptStore(self.runtime_paths.storage_root),
                CallRoom(
                    ready=self._ready,
                    reader=lambda room_id: _synced_client(room_steward(self.bots(), room_id)),
                    poster=lambda room_id: _synced_client(room_poster(self.bots(), room_id)),
                    retitle=self._retitle,
                    private_assistant=self._private_assistant,
                    has_personal_record=self._has_personal_record,
                    pending_posters=lambda poster_id: pending_higher_priority_posters(
                        self.bots(),
                        poster_id,
                        is_disabled=self.entity_is_disabled,
                    ),
                ),
                SpeechTranscriber(self.runtime_paths),
                ModelNotesWriter(self.config_provider, self.runtime_paths),
                config_provider=self.config_provider,
                clock=self.clock,
            )
            self.apply_published_config(self.config_provider())
        return self._service

    async def _has_personal_record(self, room_id: str) -> bool:
        """Recognize a recorded personal room even if its assistant is not running and its marker is missing."""
        try:
            return await asyncio.to_thread(is_personal_room, self.runtime_paths, room_id)
        except (OSError, ValueError):
            raise CallRefusedError(code="unavailable", message="The destination cannot be checked right now.") from None

    async def _private_assistant(self, room_id: str, owner_user_id: str, expected_assistant: str | None) -> str | None:
        """Check this exact private room against the current runtime and its elected poster."""
        config = self.config_provider()
        unavailable = CallRefusedError(
            code="unavailable",
            message="The private destination cannot be checked right now.",
        )
        if not self._ready(room_id):
            raise unavailable
        bots = self.bots()
        retained_agent = None
        if config.personal_rooms is None and expected_assistant is not None:
            # The pinned assistant can prove audience drift even when another bot is elected to post.
            assistant = joined_bot(bots, room_id, expected_assistant)
            if assistant is None or not assistant.first_sync_complete:
                raise unavailable
            retained_agent = assistant.agent_name
        try:
            verified = await verify_private_personal_destination(
                config,
                self.runtime_paths,
                bots,
                owner_user_id,
                room_id,
                retained_agent=retained_agent,
            )
        except (HTTPException, OSError, ValueError):
            raise unavailable from None
        if not self._ready(room_id) or config is not self.config_provider():
            raise unavailable
        if verified is None:
            return None
        poster = _synced_client(room_poster(self.bots(), room_id))
        if poster is None or poster.user_id != verified:
            raise unavailable
        return verified

    def _ready(self, room_id: str) -> bool:
        """Return whether the room can be read and posted to: bound, call transcripts on, its steward and poster synced.

        A room without them has no agent only once every running bot has synced: one that has not does not know its
        rooms yet, and a room it alone is in would read as having no agent.
        """
        bots = self.bots()
        acting = [bot for bot in (room_steward(bots, room_id), room_poster(bots, room_id)) if bot is not None]
        return (
            self._bound
            and self.config_provider().calls.transcripts.enabled
            and any(bot.running for bot in bots.values())
            and all(bot.first_sync_complete for bot in acting or bots.values() if bot.running)
        )

    def _retitle(self, room_id: str, thread_id: str, event_id: str, body: str) -> None:
        """Have the room's poster summarize the thread now, whatever its count, counting the message it just posted."""
        poster = room_poster(self.bots(), room_id) if self._ready(room_id) else None
        if poster is not None:
            poster.post_response_effects.retitle_thread(room_id, thread_id, event_id=event_id, body=body)

    async def _run(self) -> None:
        while True:
            await self.sleep(await self._pass())

    async def _pass(self) -> float:
        """Check every call, and return how long to wait before the next pass.

        While call transcripts are off, a pass holds the store to the one-day limit, touching no Matrix, and makes no
        call database where there is none.
        """
        try:
            if self.config_provider().calls.transcripts.enabled:
                return await self._made_service().tick()
            if self._service is not None or database_path(self.runtime_paths.storage_root).exists():
                await self._made_service().tick_while_off()
        except Exception:
            logger.exception("call_transcripts_pass_failed")
        return _IDLE_SECONDS


def _synced_client(bot: AgentBot | None) -> nio.AsyncClient | None:
    """Return the bot's client once it runs and has synced its rooms."""
    return bot.client if bot is not None and bot.running and bot.first_sync_complete else None
