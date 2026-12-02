"""Thread snooze runtime binding for the orchestrator: room state in, wake messages out."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import nio

from mindroom.background_tasks import SupervisedLoop
from mindroom.logging_config import get_logger
from mindroom.requester_identity import is_human_requester_id, is_persisted_managed_entity_id
from mindroom.room_settings import seed_room_settings
from mindroom.room_steward import room_poster, room_steward
from mindroom.thread_snooze import (
    SNOOZE_RETRY_DELAY,
    THREAD_SNOOZE_CONTENT_KEY,
    Snooze,
    SnoozeClear,
    SnoozeUnavailableError,
    ThreadSnoozeRuntime,
    snooze_from_state_event,
    wake_message_body,
)
from mindroom.thread_tags import (
    RESOLVED_THREAD_TAG,
    SNOOZED_THREAD_TAG,
    ThreadTagsPermissionError,
    get_thread_tag_content,
    get_thread_tags,
    remove_thread_tag,
)
from mindroom.turn_restrictions import UNRESTRICTED, TurnRestrictions, turn_restrictions_extra_content

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from datetime import datetime
    from typing import Any

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.reactive_triggers.service import ReactiveTriggerService
    from mindroom.thread_tags import ThreadTagRecord


logger = get_logger(__name__)


@dataclass
class ThreadSnoozeRuntimeCoordinator:
    """Feed the snooze index from room state and live tag events, and wake threads through the running bots."""

    name = "thread_snooze"
    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config]
    bots: Callable[[], Mapping[str, AgentBot]]
    reactive_triggers: ReactiveTriggerService | None = None
    _runtime: ThreadSnoozeRuntime = field(init=False)
    _loop: SupervisedLoop = field(init=False)
    _restored_rooms: set[str] = field(default_factory=set, init=False)
    _restore_locks: dict[str, asyncio.Lock] = field(default_factory=dict, init=False)
    _restore_retries: dict[str, asyncio.Task[None]] = field(default_factory=dict, init=False)
    # Threads whose tag a live event touched while their room's state was being read; that snapshot is older.
    _live_during_restore: dict[str, set[str]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        """Create the snooze index and its supervised wake loop."""
        self._runtime = ThreadSnoozeRuntime(self)
        self._loop = SupervisedLoop("thread_snooze", self._runtime.run)

    async def sync(self, config: Config) -> None:  # noqa: ARG002 - snoozes need no config to wake
        """Start the wake loop."""
        self._loop.start()

    async def stop(self) -> None:
        """Stop the wake loop and any pending room restore retry."""
        retries = list(self._restore_retries.values())
        self._restore_retries.clear()
        for retry in retries:
            retry.cancel()
        await asyncio.gather(*retries, return_exceptions=True)
        await self._loop.stop()

    def snoozed(
        self,
        room_id: str,
        thread_root_id: str,
        *,
        until: datetime,
        note: str | None,
        set_by: str,
        turn_restrictions: TurnRestrictions = UNRESTRICTED,
    ) -> None:
        """Index a snooze this runtime just wrote, mentioning its setter on wake when that is a person."""
        mention = None if self._is_bot(set_by) else set_by
        self._runtime.track(Snooze(room_id, thread_root_id, until, note, mention, turn_restrictions.derived()))

    def unsnoozed(self, room_id: str, thread_root_id: str) -> None:
        """Drop a snooze this runtime just removed."""
        self._runtime.forget(room_id, thread_root_id)

    def observe_state_event(self, room_id: str, source: Mapping[str, object]) -> None:
        """Index or drop the snooze a live raw thread tag state event sets or removes; ignore any other event."""
        parsed = self._parse_state_event(room_id, source)
        if parsed is None:
            return
        live_roots = self._live_during_restore.get(room_id)
        if live_roots is not None:
            live_roots.add(parsed[0])
        self._apply_state_event(room_id, parsed)

    def _parse_state_event(self, room_id: str, source: Mapping[str, object]) -> tuple[str, Snooze | None] | None:
        return snooze_from_state_event(
            room_id,
            source,
            is_bot=self._is_bot,
            is_mindroom_account=self._is_mindroom_account,
            is_managed_sender=self._is_persisted_managed_sender,
        )

    def _apply_state_event(self, room_id: str, parsed: tuple[str, Snooze | None]) -> None:
        thread_root_id, snooze = parsed
        if snooze is None:
            self._runtime.forget(room_id, thread_root_id)
        else:
            self._runtime.track(snooze)

    async def restore_room(self, bot: AgentBot, room_id: str) -> None:
        """Index the snoozes in a room's state when a bot joins it and no other bot has been watching it."""
        client = bot.client
        if client is None or self._still_watched(bot, room_id):
            return
        async with self._restore_locks.setdefault(room_id, asyncio.Lock()):
            if self._still_watched(bot, room_id):
                return
            # No other bot synced this room, so tag changes made meanwhile reached no callback: read it again.
            self._restored_rooms.discard(room_id)
            live_roots = self._live_during_restore[room_id] = set()
            try:
                response = await client.room_get_state(room_id)
                if not isinstance(response, nio.RoomGetStateResponse):
                    logger.warning("thread_snooze_room_state_unread", room_id=room_id, error=str(response))
                    self._retry_restore_later(room_id)
                    return
                for event in response.events:
                    parsed = self._parse_state_event(room_id, event)
                    if parsed is not None and parsed[0] not in live_roots:
                        self._apply_state_event(room_id, parsed)
                # The same read gives the room's settings, which plugins and replies read before any turn does.
                seed_room_settings(self.runtime_paths, room_id, response.events)
                self._restored_rooms.add(room_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("thread_snooze_restore_failed", agent=bot.agent_name, room_id=room_id)
                self._retry_restore_later(room_id)
            finally:
                del self._live_during_restore[room_id]

    def _retry_restore_later(self, room_id: str) -> None:
        """Read the room's state again after the retry delay, unless another retry is already pending."""
        pending = self._restore_retries.get(room_id)
        if pending is None or pending is asyncio.current_task():
            self._restore_retries[room_id] = asyncio.create_task(self._retry_restore(room_id))

    async def _retry_restore(self, room_id: str) -> None:
        # The retry stays in _restore_retries until it ends, so stop() cancels it even while it reads the room.
        try:
            await asyncio.sleep(SNOOZE_RETRY_DELAY.total_seconds())
            joined = next(self._joined_bots(room_id), None)
            if joined is None or room_id in self._restored_rooms:
                # No bot sees the room anymore; the next bot to join restores it.
                return
            await self.restore_room(joined[0], room_id)
        finally:
            if self._restore_retries.get(room_id) is asyncio.current_task():
                del self._restore_retries[room_id]

    def _still_watched(self, bot: AgentBot, room_id: str) -> bool:
        """Return whether the room is restored and another bot is joined to it, so its sync carries the room's tags."""
        return room_id in self._restored_rooms and any(
            other is not bot for other, _client in self._joined_bots(room_id)
        )

    def _is_bot(self, user_id: str) -> bool:
        return not is_human_requester_id(user_id, self.config_provider(), self.runtime_paths)

    def _is_mindroom_account(self, user_id: str) -> bool:
        """Return whether MindRoom runs this account: an agent, team, the router, or the internal user."""
        return self._is_bot(user_id) and user_id not in self.config_provider().bot_accounts

    def _is_persisted_managed_sender(self, user_id: str) -> bool:
        return is_persisted_managed_entity_id(user_id, self.config_provider(), self.runtime_paths)

    def _joined_bots(self, room_id: str) -> Iterator[tuple[AgentBot, nio.AsyncClient]]:
        """Yield the bots joined to a room with their clients, the steward first and the rest by name; none of them posts."""
        bots = self.bots()
        steward = room_steward(bots, room_id)
        for name in sorted(bots, key=lambda name: (bots[name] is not steward, name)):
            bot = bots[name]
            client = bot.client
            if bot.running and client is not None and room_id in client.rooms:
                yield bot, client

    async def _read_tag(self, room_id: str, thread_root_id: str, tag: str) -> dict[str, Any] | None:
        """Read a thread tag through the first joined bot; None when it is absent or no bot is joined."""
        joined = next(self._joined_bots(room_id), None)
        if joined is None:
            # No running bot sees the room, so its snoozes are gone for us; the next bot to start or join reads its
            # state again, even if bots restored from stored rooms see each other and no sync repeats the snooze.
            self._restored_rooms.discard(room_id)
            return None
        try:
            return await get_thread_tag_content(joined[1], room_id, thread_root_id, tag)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("thread_snooze_tag_unread", room_id=room_id, thread_root_id=thread_root_id, exc_info=True)
            raise SnoozeUnavailableError(str(exc)) from exc

    def _snooze_from_record(self, room_id: str, record: ThreadTagRecord | None) -> Snooze | None:
        if record is None or record.state_event is None:
            return None
        parsed = self._parse_state_event(room_id, record.state_event)
        return None if parsed is None else parsed[1]

    async def current_snooze(self, room_id: str, thread_root_id: str) -> Snooze | None:
        """Read current snooze state with its Matrix sender, not just the state event's content."""
        joined = next(self._joined_bots(room_id), None)
        if joined is None:
            self._restored_rooms.discard(room_id)
            return None
        try:
            state = await get_thread_tags(joined[1], room_id, thread_root_id)
        except Exception as exc:
            logger.warning("thread_snooze_tag_unread", room_id=room_id, thread_root_id=thread_root_id, exc_info=True)
            raise SnoozeUnavailableError(str(exc)) from exc
        return self._snooze_from_record(room_id, None if state is None else state.tags.get(SNOOZED_THREAD_TAG))

    async def is_resolved(self, room_id: str, thread_root_id: str) -> bool:
        """Return whether the thread carries the resolved tag."""
        return await self._read_tag(room_id, thread_root_id, RESOLVED_THREAD_TAG) is not None

    async def clear(self, snooze: Snooze) -> SnoozeClear:
        """Remove this exact snooze through the first joined bot allowed to, leaving any replacement.

        Matrix has no compare-and-swap, so the snooze is read again right before its removal, which narrows the
        window in which a person's replacement snooze could be erased.
        """
        room_id, thread_root_id = snooze.room_id, snooze.thread_root_id
        for bot, client in self._joined_bots(room_id):
            try:
                state = await get_thread_tags(client, room_id, thread_root_id)
                record = None if state is None else state.tags.get(SNOOZED_THREAD_TAG)
                if self._snooze_from_record(room_id, record) != snooze:
                    return "changed"
                tracker = (
                    self.reactive_triggers.track_tag_removal(room_id, snooze.turn_restrictions)
                    if self.reactive_triggers is not None
                    else nullcontext()
                )
                async with tracker as on_removed:
                    state = await remove_thread_tag(
                        client,
                        room_id,
                        thread_root_id,
                        SNOOZED_THREAD_TAG,
                        expected_record=record,
                        on_removed=on_removed,
                    )
            except ThreadTagsPermissionError:
                logger.info("thread_snooze_clear_denied", agent=bot.agent_name, room_id=room_id)
                continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "thread_snooze_clear_failed",
                    room_id=room_id,
                    thread_root_id=thread_root_id,
                    exc_info=True,
                )
                raise SnoozeUnavailableError(str(exc)) from exc
            return "changed" if SNOOZED_THREAD_TAG in state.tags else "cleared"
        return "not_permitted"

    async def send_ended(self, snooze: Snooze) -> bool:
        """Post the wake message into the thread as the room's poster; False when there is none or it did not deliver."""
        poster = room_poster(self.bots(), snooze.room_id)
        if poster is None:
            return False
        try:
            event_id = await poster.hook_context.send_message(
                snooze.room_id,
                wake_message_body(snooze.note),
                snooze.thread_root_id,
                "thread_snooze",
                {
                    THREAD_SNOOZE_CONTENT_KEY: {"event": "ended", "until": snooze.until.isoformat()},
                    **turn_restrictions_extra_content(snooze.turn_restrictions, derived=True),
                },
                trigger_dispatch=False,
                mentions=[snooze.mention] if snooze.mention is not None else [],
                wake_mentioned=False,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            # The runtime's retry sends it instead; the snooze is already removed, so nothing else would.
            logger.warning(
                "thread_snooze_send_failed",
                agent=poster.agent_name,
                room_id=snooze.room_id,
                thread_root_id=snooze.thread_root_id,
                exc_info=True,
            )
            return False
        return event_id is not None
