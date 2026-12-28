"""Index thread snoozes and wake the due ones through an injected delivery."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal, Protocol

from mindroom.logging_config import get_logger
from mindroom.thread_tags import (
    SNOOZED_THREAD_TAG,
    THREAD_TAGS_EVENT_TYPE,
    parse_thread_tag_record,
    parse_thread_tag_state_key,
    snooze_until,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mindroom.thread_tags import ThreadTagRecord

logger = get_logger(__name__)

SNOOZE_RETRY_DELAY = timedelta(seconds=30)
SNOOZE_STALE_AFTER = timedelta(hours=24)
_SNOOZE_NOTE_MAX_CHARS = 200
THREAD_SNOOZE_CONTENT_KEY = "io.mindroom.thread_snooze"

__all__ = [
    "SNOOZE_RETRY_DELAY",
    "SNOOZE_STALE_AFTER",
    "THREAD_SNOOZE_CONTENT_KEY",
    "Snooze",
    "SnoozeClear",
    "SnoozeDelivery",
    "SnoozeUnavailableError",
    "ThreadSnoozeRuntime",
    "snooze_from_state_event",
    "wake_message_body",
]

type _ThreadKey = tuple[str, str]
# The snooze was removed, no bot may remove it, or room state now holds a different snooze, which stays.
type SnoozeClear = Literal["cleared", "not_permitted", "changed"]


class SnoozeUnavailableError(RuntimeError):
    """A Matrix call failed; try again later."""


@dataclass(frozen=True, slots=True)
class Snooze:
    """One snoozed thread and how to announce its end."""

    room_id: str
    thread_root_id: str
    until: datetime
    record: ThreadTagRecord
    mention: str | None

    def matches_record(self, record: ThreadTagRecord | None) -> bool:
        """Compare canonical payloads, as conditional thread-tag removal does."""
        return record is not None and self.record.model_dump(mode="json") == record.model_dump(mode="json")


def _same_snooze(first: Snooze, second: Snooze) -> bool:
    """Match a snooze on the same thread, including its sender-validated mention."""
    return first is second or (first.mention == second.mention and first.matches_record(second.record))


def snooze_from_state_event(
    room_id: str,
    source: Mapping[str, object],
    *,
    is_bot: Callable[[str], bool],
    is_mindroom_account: Callable[[str], bool],
) -> tuple[str, Snooze | None] | None:
    """Read a raw thread tag state event as a snooze, a removal, or neither.

    ``is_bot`` names every bot, which is never mentioned; ``is_mindroom_account`` names the accounts MindRoom runs,
    the only ones trusted to write a snooze on behalf of the person it names.
    """
    if source.get("type") != THREAD_TAGS_EVENT_TYPE:
        return None
    parsed_state_key = parse_thread_tag_state_key(source.get("state_key"))
    if parsed_state_key is None or parsed_state_key[1] != SNOOZED_THREAD_TAG:
        return None
    thread_root_id = parsed_state_key[0]

    record = parse_thread_tag_record(SNOOZED_THREAD_TAG, source.get("content"))
    until = snooze_until(record)
    if record is None or until is None:
        return thread_root_id, None

    # A person may only name themselves; a MindRoom account writes on behalf of the person it names.
    sender = source.get("sender")
    sender_vouches = sender == record.set_by or (isinstance(sender, str) and is_mindroom_account(sender))
    mention = record.set_by if sender_vouches and not is_bot(record.set_by) else None
    return thread_root_id, Snooze(
        room_id=room_id,
        thread_root_id=thread_root_id,
        until=until,
        record=record,
        mention=mention,
    )


def wake_message_body(note: str | None) -> str:
    """Return the wake message body with the note on one line, cut to its limit."""
    one_line_note = " ".join((note or "").split())[:_SNOOZE_NOTE_MAX_CHARS]
    if not one_line_note:
        return "⏰ Snooze ended"
    return f"⏰ Snooze ended: {one_line_note}"


class SnoozeDelivery(Protocol):
    """Matrix work the runtime needs to wake one thread."""

    async def current_snooze(self, snooze: Snooze) -> Snooze | None:
        """Return the current snooze, or None when gone or no bot can see the room."""
        ...

    async def is_resolved(self, room_id: str, thread_root_id: str) -> bool:
        """Return whether the thread carries the resolved tag."""
        ...

    async def clear(self, snooze: Snooze) -> SnoozeClear:
        """Attempt to remove only the observed snooze."""
        ...

    async def send_ended(self, snooze: Snooze) -> bool:
        """Post the wake message; False when it was not delivered."""
        ...


@dataclass(slots=True)
class _Entry:
    snooze: Snooze
    next_try: datetime


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ThreadSnoozeRuntime:
    """In-memory index of snoozed threads that wakes each one at its time."""

    def __init__(self, delivery: SnoozeDelivery, *, clock: Callable[[], datetime] = _utc_now) -> None:
        self._delivery = delivery
        self._clock = clock
        self._snoozes: dict[_ThreadKey, _Entry] = {}
        # Wake messages whose snooze is already cleared; kept apart so the sync echo of the removal keeps them.
        self._pending_sends: dict[_ThreadKey, _Entry] = {}
        self._changed = asyncio.Event()

    def track(self, snooze: Snooze, *, verified_write: bool = False) -> None:
        """Index a snooze, discarding a pending notice immediately only on a verified write."""
        key = snooze.room_id, snooze.thread_root_id
        pending = self._pending_sends.get(key)
        if pending is not None:
            if verified_write:
                del self._pending_sends[key]
                self._changed.set()
            elif _same_snooze(pending.snooze, snooze):
                # A late copy of the snooze whose wake message is waiting.
                return
        entry = self._snoozes.get(key)
        if entry is not None and _same_snooze(entry.snooze, snooze):
            # The same snooze observed again keeps its entry, so a wake in progress and a pending retry delay stand.
            return
        self._snoozes[key] = _Entry(snooze, snooze.until)
        self._changed.set()

    def forget(self, room_id: str, thread_root_id: str) -> None:
        """Drop a thread's snooze from the index."""
        self._snoozes.pop((room_id, thread_root_id), None)
        self._changed.set()

    def _next_due(self) -> datetime | None:
        """Return when the next wake or retry is due."""
        # For a thread with a pending notice, its retry checks which snooze is current before any new wake.
        scheduled = (entry.next_try for key, entry in self._snoozes.items() if key not in self._pending_sends)
        return min((*scheduled, *(entry.next_try for entry in self._pending_sends.values())), default=None)

    async def _wake_due(self) -> None:
        """Wake every snooze and retry every wake message whose time has come."""
        now = self._clock()
        for key, entry in list(self._pending_sends.items()):
            if entry.next_try <= now:
                await self._retry_send(key, entry)
        for key, entry in list(self._snoozes.items()):
            if entry.next_try <= now and self._snoozes.get(key) is entry and key not in self._pending_sends:
                try:
                    await self._wake(key, entry)
                except SnoozeUnavailableError as exc:
                    if self._snoozes.get(key) is not entry:
                        continue
                    if self._clock() - entry.snooze.until > SNOOZE_STALE_AFTER:
                        logger.warning(
                            "thread_snooze_stale_dropped",
                            room_id=key[0],
                            thread_root_id=key[1],
                            error=str(exc),
                        )
                        del self._snoozes[key]
                        continue
                    logger.warning("thread_snooze_wake_retry", room_id=key[0], thread_root_id=key[1], error=str(exc))
                    entry.next_try = self._clock() + SNOOZE_RETRY_DELAY

    async def run(self) -> None:
        """Wake due snoozes, then sleep until the next one or until the index changes."""
        while True:
            self._changed.clear()
            await self._wake_due()
            due = self._next_due()
            timeout = None if due is None else max(0.0, (due - self._clock()).total_seconds())
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._changed.wait(), timeout)

    async def _wake(self, key: _ThreadKey, entry: _Entry) -> None:
        snooze = entry.snooze
        current = await self._delivery.current_snooze(snooze)
        if self._snoozes.get(key) is not entry:
            return
        if current is None:
            self._drop(key, entry)
            return
        if not _same_snooze(snooze, current):
            self.track(current)
            return

        if self._clock() - snooze.until > SNOOZE_STALE_AFTER:
            if await self._clear(key, entry):
                logger.info("thread_snooze_stale_cleared", room_id=key[0], thread_root_id=key[1])
            return

        resolved = await self._delivery.is_resolved(*key)
        if self._snoozes.get(key) is not entry:
            return
        if await self._clear(key, entry) and not resolved:
            current = self._snoozes.get(key)
            if current is not None and not _same_snooze(current.snooze, snooze):
                # A different echo arrived during clear; reconcile it before sending, just as on retry.
                self._pending_sends[key] = entry
                await self._retry_send(key, entry)
            else:
                await self._send(key, snooze)

    async def _clear(self, key: _ThreadKey, entry: _Entry) -> bool:
        """Remove the snooze from room state; True when it was removed and the wake goes on."""
        cleared = await self._delivery.clear(entry.snooze)
        if cleared == "changed":
            # Room state holds another snooze now: keep the entry, and the next pass reads room state again.
            logger.info("thread_snooze_changed_before_clear", room_id=key[0], thread_root_id=key[1])
            if self._snoozes.get(key) is entry:
                entry.next_try = self._clock() + SNOOZE_RETRY_DELAY
            return False
        self._drop(key, entry)
        if cleared == "not_permitted":
            logger.warning("thread_snooze_clear_not_permitted", room_id=key[0], thread_root_id=key[1])
            return False
        return True

    async def _send(self, key: _ThreadKey, snooze: Snooze) -> None:
        if await self._delivery.send_ended(snooze):
            self._pending_sends.pop(key, None)
            return
        current = self._snoozes.get(key)
        if current is not None and _same_snooze(current.snooze, snooze):
            # A late copy of this ended snooze arrived meanwhile; the retry below replaces it.
            del self._snoozes[key]
        logger.warning("thread_snooze_send_retry", room_id=key[0], thread_root_id=key[1])
        self._pending_sends[key] = _Entry(snooze, self._clock() + SNOOZE_RETRY_DELAY)

    async def _retry_send(self, key: _ThreadKey, entry: _Entry) -> None:
        if self._pending_sends.get(key) is not entry:
            return
        if self._clock() - entry.snooze.until > SNOOZE_STALE_AFTER:
            logger.info("thread_snooze_stale_send_dropped", room_id=key[0], thread_root_id=key[1])
            self._pending_sends.pop(key, None)
            return
        try:
            resolved = await self._delivery.is_resolved(*key)
            current = None if resolved else await self._delivery.current_snooze(entry.snooze)
        except SnoozeUnavailableError as exc:
            logger.warning("thread_snooze_send_retry", room_id=key[0], thread_root_id=key[1], error=str(exc))
            entry.next_try = self._clock() + SNOOZE_RETRY_DELAY
            return
        if self._pending_sends.get(key) is not entry:
            return
        if resolved:
            logger.info("thread_snooze_resolved_send_dropped", room_id=key[0], thread_root_id=key[1])
            del self._pending_sends[key]
            return
        if current is not None and not _same_snooze(entry.snooze, current):
            del self._pending_sends[key]
            self.track(current)
            return
        await self._send(key, entry.snooze)

    def _drop(self, key: _ThreadKey, entry: _Entry) -> None:
        if self._snoozes.get(key) is entry:
            del self._snoozes[key]
